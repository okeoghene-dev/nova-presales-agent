"""Synthetic replays of the four supplied console sessions and the Windows adapter."""
from contextlib import redirect_stdout
from datetime import date
import io
import unittest
from unittest.mock import patch

import agent
import local_voice
import main
import tools
from test_interpretation import model_turn
from test_nova import LINK, turn


class ModeReplays(unittest.TestCase):
    def setUp(self):
        for p in (patch("timing.today", return_value=date(2026, 12, 16)), patch("tools.CALENDLY_LINK", LINK)):
            p.start()
            self.addCleanup(p.stop)
        self.chat, self.state = agent.new_conversation()

    def say(self, text, *responses):
        return turn(self.chat, self.state, text, *responses)

    def test_interview_people_need_solution(self):
        self.state["interview"] = True
        self.say("I want to explore both")
        self.say("I would like to automate our sales pipeline")
        reply = self.say("50 people but 10 people need the solution.")
        self.assertIn("50 employees", reply)
        self.assertIn("10 people", reply)
        self.assertIn("When", reply)
        self.say("in 3 months")
        self.assertIn("$890", self.say("Tell me about your pricing."))
        self.assertIn("funding", self.say("Okay that works"))
        self.assertNotIn("budget_signal", self.state["lead_profile"])
        self.assertIn("Intended users: 10", self.say("No budget yet."))
        self.assertIn("3/6", self.say("confirm"))

    def test_users_are_not_a_total_and_cannot_bypass_consistency(self):
        self.state["interview"] = True
        self.say("Analytics")
        self.say("Track leads")
        self.say("10 people need access")
        self.assertNotIn("company_size", self.state["lead_profile"])
        self.say("5 employees but 10 people need the solution")
        self.assertEqual(self.state["asked_field"], "user_scope")
        self.assertNotIn("Qualification score", self.say("confirm"))

    def test_auto_handles_crm_variants_without_inference(self):
        for goal in ("I would like to simplify the workflow from our crm across all our tools",
                     "I want to simplify our tools work flow mainly the CRM"):
            chat, state = agent.new_conversation()
            state["auto"] = True
            with patch.object(agent, "call_ollama") as model:
                for text in ("Tell me about the workflow solution", goal):
                    chat.append({"role":"user", "content":text})
                    reply = agent.run_agent_turn(chat, state)
                model.assert_not_called()
            self.assertIn("people", reply)
            self.assertEqual(state["lead_profile"]["use_case"], goal)

    def quarter(self):
        self.state["lean"] = True
        for text in ("Tell me about the analytics product", "Our sales pipeline.", "50", "in q4"):
            self.say(text)
        self.assertEqual(self.state["timeline_label"], "October to December 2026")

    def test_lean_adjusts_year_and_budget_together(self):
        self.quarter()
        review = self.say("No 2027, no budget has been set yet.")
        self.assertIn("October to December 2027", review)
        self.assertIn("Budget: no budget has been set yet", review)
        self.assertNotIn("2026", review)
        self.assertIn("2/6", self.say("confirm"))

    def test_correction_after_result_revokes_offer(self):
        self.quarter()
        self.say("no budget yet")
        self.assertIn(LINK, self.say("confirm"))
        review = self.say("No, the timeline should be in 2027.")
        self.assertIn("October to December 2027", review)
        for key in ("profile_confirmed_by_user", "assigned_pe", "booking_offered", "lead_score"):
            self.assertNotIn(key, self.state)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "repeat"))
        self.assertIn("2/6", self.say("confirm"))

    def test_numeric_year_after_quarter_is_not_assumed_to_be_money(self):
        self.quarter()
        self.assertIn("budget amount", self.say("2027"))
        self.assertNotIn("budget_signal", self.state["lead_profile"])
        review = self.say("No, 2027, and no budget yet.")
        self.assertIn("October to December 2027", review)
        self.assertIn("Budget: no budget yet", review)

    def test_pricing_question_with_separate_disclosure(self):
        self.quarter()
        review = self.say("What is your pricing? No budget yet.")
        self.assertIn("$89", review)
        self.assertIn("Budget: No budget yet", review)

    def test_ambiguous_or_expired_year_blocks_confirmation(self):
        for phrase in ("No 2027 or 2028", "No, 2024"):
            self.chat, self.state = agent.new_conversation()
            self.quarter()
            self.say("no budget yet")
            self.say(phrase)
            self.assertNotIn("timeline", self.state["lead_profile"])
            self.assertNotIn("Qualification score", self.say("confirm"))

    def test_no_period_to_inherit_requires_clarification(self):
        self.quarter()
        self.say("next month")
        self.say("No 2027, no budget has been set yet.")
        self.assertNotIn("timeline", self.state["lead_profile"])
        self.assertIn("budget_signal", self.state["lead_profile"])

    def test_natural_preserves_both_goals_despite_partial_model(self):
        self.say("Tell me about both products.")
        goal = "I would like to automate our sales pipeline and measure the conversion rates"
        reply = self.say(goal, model_turn(use_case="measure the conversion rates"))
        self.assertIn("Workflow Engine", reply)
        self.assertIn("Analytics", reply)
        self.assertEqual(self.state["lead_profile"]["use_case"], goal)
        answer = self.say("how about foe workflow?")
        self.assertIn("Workflow Engine", answer)
        self.assertNotIn("employee count", answer)
        reply = self.say("I also want to autoate our sales pipeline you only talked about analytics")
        self.assertIn("Workflow Engine", reply)
        self.assertNotEqual(reply, answer)
        self.assertEqual(self.state["product_context"], "both")
        self.assertEqual(self.state["asked_field"], "company_size")
        self.say("200", model_turn(company_size="200"))
        self.say("by q3", model_turn(timeline="q3"))
        reply = self.say("Tell me about the pricing for both solutions, no budget has been set for now.")
        for check in ("$49", "$89", "Budget: no budget has been set for now", "September 2027"):
            self.assertIn(check, reply)
        self.assertIn("3/6", self.say("confirm"))

    def test_price_followup_uses_previous_topic(self):
        self.state["interview"] = True
        self.say("both")
        self.say("What does Analytics cost?")
        reply = self.say("What about Workflow?")
        self.assertIn("$49", reply)
        self.assertNotIn("$89", reply)
        self.assertEqual(self.state["product_context"], "both")


class WindowsVoiceTests(unittest.TestCase):
    def test_keyboard_never_opens_microphone(self):
        with patch("local_voice.windows_speech") as speech, patch("builtins.input", return_value="Analytics"):
            self.assertEqual(local_voice.LocalVoice().read(), "Analytics")
            speech.assert_not_called()

    def test_review_correct_and_discard(self):
        with patch("local_voice.windows_speech", return_value={"heard": "confirm"}), \
                patch("builtins.input", side_effect=["", "", "", "no budget yet", "", "send"]), \
                redirect_stdout(io.StringIO()):
            voice = local_voice.LocalVoice()
            self.assertEqual(voice.read(), "")
            self.assertEqual(voice.read(), "no budget yet")
            self.assertEqual(voice.read(), "confirm")

    def test_failure_retains_typed_path(self):
        with patch("local_voice.windows_speech", side_effect=RuntimeError("private")), \
                patch("builtins.input", side_effect=["", "Analytics"]), redirect_stdout(io.StringIO()) as out:
            voice = local_voice.LocalVoice()
            voice.speak({}, "hello")
            self.assertTrue(voice.muted)
            self.assertEqual(voice.read(), "")
            self.assertEqual(voice.read(), "Analytics")
        self.assertNotIn("private", out.getvalue())

    def test_guarded_loop_no_credentials_or_booking(self):
        replies = ["", "send", "Track leads", "50", "next month", "no budget yet", "", "", "debug", "confirm", "quit"]
        with patch("builtins.input", side_effect=replies), patch("agent.call_ollama") as model, \
                patch("main_voice.create_client") as remote, patch("tools.CALENDLY_LINK", LINK), \
                patch("local_voice.windows_speech", return_value={"heard":"Analytics"}) as speech, \
                redirect_stdout(io.StringIO()) as out:
            main.main(interview=True, voice=local_voice.LocalVoice(brief=True))
        model.assert_not_called()
        remote.assert_not_called()
        self.assertIn("Confirmed: False", out.getvalue())
        self.assertIn("3/6", out.getvalue())
        self.assertNotIn(LINK, out.getvalue())
        self.assertNotIn("Qualification score", str(speech.call_args_list))
