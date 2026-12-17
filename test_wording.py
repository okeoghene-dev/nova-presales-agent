"""One-pass conversational generation, safety boundaries and lean-mode regressions."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import agent
import demo
import main
import main_voice
from interpretation import LEAN_SCHEMA, TURN_SCHEMA, decode
from test_interpretation import model_turn
from test_nova import final, turn
from wording import checked_line

GOAL = "We want to see how many leads turn into sales."
ASK = "You want to see how many leads turn into sales. How large is your company?"


class WordingTests(unittest.TestCase):
    def setUp(self):
        self.chat, self.state = agent.new_conversation()
        turn(self.chat, self.state, "Analytics")

    def say(self, text, **fields):
        return turn(self.chat, self.state, text, model_turn(**fields))

    def test_one_call_sparse_json_and_no_extra_state(self):
        response = final(json.dumps(dict(intent="discovery", use_case=GOAL[:-1], say=ASK)))
        response.update(total_duration=2000000000, eval_count=25)
        self.chat.append(dict(role="user", content=GOAL))
        with patch.object(agent, "call_ollama", return_value=response) as llm:
            self.assertEqual(agent.run_agent_turn(self.chat, self.state), ASK)
            llm.assert_called_once()
            self.assertEqual(llm.call_args.kwargs["schema"], TURN_SCHEMA)
        self.assertEqual(self.state["last_usage"]["eval_count"], 25)
        self.assertEqual(self.state["last_wording"], "Llama follow-up")
        self.assertEqual(self.state["asked_field"], "company_size")
        self.assertNotIn("_draft", self.state)
        self.assertEqual(main_voice.spoken_reply(self.state, ASK), "How large is your company?")

    def test_generated_discovery_then_protected_review(self):
        self.assertEqual(self.say(GOAL, use_case=GOAL[:-1], say=ASK), ASK)
        timing = "Thanks for sharing. When would you like to get started?"
        self.assertEqual(self.say("60 employees", company_size="60 employees", say=timing), timing)
        budget = "Do you have a budget in mind, or would pricing help first?"
        self.assertEqual(self.say("this month", timeline="this month", say=budget), budget)
        review = self.say("budget approved", budget_signal="budget approved", say=timing)
        self.assertIn("Please review", review)
        self.assertNotIn(timing, review)
        self.assertNotIn("lead_score", self.state)
        with patch.object(agent, "call_ollama") as llm, patch("tools.CALENDLY_LINK", ""):
            self.assertIn("Qualification score", turn(self.chat, self.state, "confirm"))
            llm.assert_not_called()

    def test_claims_wrong_fields_and_malformed_drafts_are_dropped(self):
        for draft in ["Your engineer is Alex. How large is your company?",
                      "It's $20. How large is your company?", "You're qualified. How large is your company?",
                      "Your demo is booked. How large is your company?", "When would you like to start?",
                      "You want to automate tickets. How large is your company?",
                      "How large is your company? https://example.invalid", "How large is your company?\n",
                      "How large is your company? How many employees?", "X" * 160, ["not a string"]]:
            with self.subTest(draft=draft):
                chat, state = agent.new_conversation()
                turn(chat, state, "Analytics")
                reply = turn(chat, state, GOAL, model_turn(use_case=GOAL[:-1], say=draft))
                self.assertTrue("Roughly how many" in reply or reply == "How large is your company?")
                self.assertNotIn(str(draft), str(chat))
                self.assertNotIn("_draft", state)
                self.assertEqual(state["raw_details"], {"use_case": GOAL[:-1]})

    def test_concept_check_and_independent_question(self):
        question = "How many people work at your company?"
        line = "You want to track conversions. " + question
        self.assertEqual(checked_line(line, "company_size", GOAL), line)
        self.assertEqual(checked_line(line, "company_size", "sync tickets"), question)
        self.assertEqual(checked_line(line, "company_size", "don't track conversions"), question)
        self.assertEqual(checked_line("Your demo is booked. " + question, "company_size"), question)

    def test_observed_live_reflection_plus_local_goal_recovery(self):
        line = "You want to track the conversion of leads into sales."
        reply = self.say(GOAL, intent="overview", say=line)
        self.assertEqual(reply, line + " Roughly how many people work at your company?")
        self.assertEqual(self.state["last_wording"], "Llama reflection")
        self.assertEqual(self.state["asked_field"], "company_size")
        self.assertNotIn(line, main_voice.spoken_reply(self.state, reply))
        self.assertNotIn("lead_score", self.state)

    def test_pricing_only_uses_canonical_facts(self):
        for draft in ("Of course!", "Sure, it's free.", "The price is $10.", "Your engineer is Sam."):
            price = self.say("Show pricing", intent="question", topics=["pricing"], say=draft)
            self.assertIn("$89", price)
            self.assertEqual(draft in price, draft == "Of course!")
            self.assertNotIn("lead_profile", self.state)

    def test_clarification_and_escalation_stay_deterministic(self):
        self.say(GOAL, use_case=GOAL[:-1])
        self.say("100", company_size="100")
        draft = "When would you like to start?"
        reply = self.say("January or February", timeline="January", say=draft)
        self.assertIn("January or February", reply)
        self.assertNotIn(draft, reply)
        answer = self.say("Human please", intent="handoff", say="Sure!")
        self.assertIn("No human has been notified", answer)
        self.assertNotIn("Sure!", answer)

    def test_lean_shortcuts_and_interpretation(self):
        self.state["lean"] = True
        with patch.object(agent, "call_ollama") as llm:
            for text in [GOAL, "60 employees", "next month", "pricing first"]:
                self.chat.append(dict(role="user", content=text))
                agent.run_agent_turn(self.chat, self.state)
            llm.assert_not_called()
        self.chat.append(dict(role="user", content="the purse strings are closed"))
        with patch.object(agent, "call_ollama", return_value=model_turn(
                budget_group="unfunded", say="Of course!")) as llm:
            review = agent.run_agent_turn(self.chat, self.state)
            self.assertEqual(llm.call_args.kwargs["schema"], LEAN_SCHEMA)
            self.assertNotIn("say", LEAN_SCHEMA["properties"])
            self.assertIn("no funding", review)
            self.assertNotIn("Of course!", review)

    def test_mode_switches_are_local(self):
        with patch("builtins.input", side_effect=["lean", "debug", "natural", "debug", "exit"]), \
                patch("main.run_agent_turn") as run, redirect_stdout(io.StringIO()) as out:
            main.main()
            run.assert_not_called()
        self.assertIn("Mode: lean", out.getvalue())
        self.assertIn("Mode: natural", out.getvalue())

    def test_hybrid_walkthrough_limits_calls_and_rechecks_after_correction(self):
        response = model_turn("overview", say="You want to track the conversion of leads into sales.")
        response["eval_count"] = 82
        with patch.object(agent, "call_ollama", return_value=response) as llm, \
                patch("tools.CALENDLY_LINK", "https://calendly.com/nova-test-fixture/synthetic-demo"), \
                redirect_stdout(io.StringIO()) as out:
            demo.hybrid_demo()
            llm.assert_called_once()
        transcript = out.getvalue()
        self.assertIn("4/6 (hot)", transcript)
        self.assertIn("2/6 (warm)", transcript)
        self.assertIn("$890 per month", transcript)
        self.assertNotIn("https://", transcript)
        self.assertNotIn("flagged", transcript)

    def test_hybrid_walkthrough_never_reports_offline_recovery_as_live(self):
        with patch.object(agent, "call_ollama", side_effect=ConnectionRefusedError()) as llm, \
                redirect_stdout(io.StringIO()) as out:
            with self.assertRaisesRegex(SystemExit, "Check the local model"):
                demo.hybrid_demo()
            llm.assert_called_once()
        self.assertNotIn("Verified one local request", out.getvalue())

    def test_schema_still_rejects_authority_and_unsupported_types(self):
        for proposal in ({"say": ASK}, {"intent": "discovery", "score": 6},
                         {"intent": "question", "topics": "pricing"}):
            with self.assertRaises(ValueError):
                decode(json.dumps(proposal))
        self.assertIsNone(checked_line("Thanks! Pay me.", None))
