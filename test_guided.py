"""Short-intent and approval regressions. Local stubs only."""
from contextlib import redirect_stdout
from datetime import date
import io
import json
from unittest import TestCase
from unittest.mock import patch

import agent
import evaluate_dialogue
import guided
import main
import qualification
from evaluate_dialogue import BOTH_REVIEW, REVIEW
from evaluate_guided import send


def answer(label, **extra):
    return {"message": {"role":"assistant", "content":json.dumps({"intent":label, **extra} if extra else label)}}


class GuidedTests(TestCase):
    def setUp(self):
        for p in (patch("timing.today", return_value=date(2026, 12, 16)),
                  patch("agent.call_ollama", return_value=answer("conversion"))):
            self.model = p.start()
            self.addCleanup(p.stop)
        self.reset()

    def reset(self):
        self.chat, self.state = agent.new_conversation()
        # Isolate intent routing here. Mixed intent/wording calls are covered in test_guided_dialogue.
        self.state.update(guided=True, voice_trial=True, guided_wording=False)
        self.model.reset_mock()

    def say(self, text):
        return send(self.chat, self.state, text)

    def test_auto_stress(self):
        self.assertEqual(evaluate_dialogue.evaluate(), ([], 0))

    def test_review_with_repeated_confirmation_and_real_interpretation_route(self):
        for text in BOTH_REVIEW:
            self.say(text)
        self.model.assert_called_once()
        self.assertEqual(self.model.call_args.kwargs["schema"], guided.SCHEMA)
        self.assertEqual(self.model.call_args.kwargs["timeout"], guided.SHORT_TIMEOUT)
        self.assertEqual(self.model.call_args.kwargs["limit"], 8)
        self.assertIn("3/6", self.say("This looks good. Confirm, confirm"))
        self.assertTrue(qualification.confirmed(self.state))
        self.assertNotIn("booking_offered", self.state)
        self.model.assert_called_once()

    def test_sales_conversation_requires_a_choice(self):
        self.say("Analytics")
        self.assertIn("conversion rates", self.say("I would like to see our sales conversation."))
        self.say("yes")
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        self.assertIn("people", self.say("The first one"))
        self.assertEqual(self.state["lead_profile"]["use_case"], "Measure sales conversion rates")
        self.model.assert_not_called()

    def test_sales_conversations_can_be_literal(self):
        self.say("Analytics")
        self.say("Sales conversations")
        self.assertIn("don't say", self.say("second"))
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        self.model.assert_not_called()

    def test_repeated_overview_cancels_sales_choice(self):
        self.say("Analytics")
        self.say("Sales conversations")
        self.assertIn("dashboards", self.say("Tell me about the analytics products."))
        self.assertNotIn("sales_choice", self.state)
        self.model.assert_not_called()

    def test_pending_paraphrase_and_followup(self):
        self.say("Analytics")
        text = "Deals keep dying before signature."
        self.assertIn("drop out", self.say(text))
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        self.assertIn("people", self.say("yes"))
        self.assertEqual(self.state["lead_profile"]["use_case"], text)
        self.assertFalse(qualification.confirmed(self.state))
        self.model.assert_called_once()

    def test_rejected_goal_stays_out_of_profile(self):
        self.say("Analytics")
        self.say("Deals keep dying before signature.")
        self.say("not quite")
        self.say("yes")
        self.assertNotIn("goal_proposal", self.state)
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))

    def test_wrong_intent_does_not_invent_reflection(self):
        self.say("Analytics")
        r = self.say("We want to compare repeat purchase patterns across stores.")
        self.assertIn("another purchase", r)
        self.assertNotIn("closed sale", r)
        self.model.assert_called_once()

    def test_guard_rejects_bad_json_invented_outcome_and_timeout(self):
        for failure in (TimeoutError(), answer("booked"), answer("goal", url="https://invalid.example"),
                        {"message":{"role":"assistant","content":"not JSON"}},
                        {"message":{"role":"assistant","content":'{"intent":"goal"}',"tool_calls":[{}]}}):
            self.reset()
            self.model.side_effect = [failure]
            self.say("Analytics")
            r = self.say("The team is drowning in admin")
            self.assertIn("local fallback", self.state["last_interpreter"])
            self.assertNotIn("https", r)
            self.assertNotIn("lead_profile", self.state)
            self.model.assert_called_once()

    def test_auto_voice_has_no_large_retry(self):
        self.state.update(auto=True, guided=False)
        self.say("Analytics")
        self.assertIn("shorter replies", self.say("What about " + "extra details " * 25 + "?"))
        self.model.assert_not_called()
        self.model.side_effect = TimeoutError()
        self.assertIn("can't verify", self.say("Can you handle voice messages?"))
        self.model.assert_called_once()
        self.assertEqual(self.model.call_args.kwargs["timeout"], guided.TURN_TIMEOUT)

    def test_correction_overrides_apparent_consent(self):
        for text, key, value in (("Confirm, except two employees", "company_size", "2"),
                                 ("Yes but next year instead", "timeline", "next year"),
                                 ("Confirm, but update our budget to $8k", "budget_signal", "$8k"),
                                 ("No, change the budget to $0", "budget_signal", "$0"),
                                 ("No, we haven't put money aside", "budget_signal", "we haven't put money aside")):
            self.reset()
            for line in REVIEW:
                self.say(line)
            self.say(text)
            self.assertEqual(self.state["raw_details"][key], value)
            self.assertFalse(qualification.confirmed(self.state))
            self.assertNotIn("lead_score", self.state)
            self.model.assert_called_once()

    def test_uncertain_confirmation_cancels_previous_review(self):
        for line in REVIEW:
            self.say(line)
        self.say("Confirm? I think so")
        self.assertNotIn("pending_review", self.state)
        self.say("confirm")
        self.assertNotIn("lead_score", self.state)
        self.assertIn("pending_review", self.state)

    def test_outside_question_does_not_store_goal(self):
        self.say("Analytics")
        self.model.return_value = answer("outside")
        self.assertIn("Loomstack", self.say("Can you recommend a film?"))
        self.assertNotIn("lead_profile", self.state)
        self.assertNotIn("goal_proposal", self.state)
        self.assertIn("dashboard", self.say("Give me an example."))
        self.assertNotIn("lead_profile", self.state)
        self.model.assert_called_once()

    def test_followup_description_keeps_both_selected(self):
        self.say("Both")
        self.assertIn("dashboards", self.say("Tell me about the analytics products."))
        self.assertEqual(self.state.get("product_context"), "both")
        self.model.assert_not_called()

    def test_console_restart_and_switch(self):
        with patch("builtins.input",side_effect=["Analytics","Track lead conversions","debug","restart",
                                                 "debug","auto","debug","quit"]),redirect_stdout(io.StringIO()) as out:
            main.main(mode="guided")
        self.assertEqual(self.model.call_count, 3)  # warm-up, opening question, goal intent
        self.assertEqual(out.getvalue().count("Mode: guided"), 2)
        self.assertIn("Mode: auto", out.getvalue())
        self.assertIn("Llama intent conversion", out.getvalue())
