"""Synthetic session and business-policy checks with unavailable inference."""
import http.client
import json
from datetime import date
from unittest import TestCase
from unittest.mock import patch

import agent
import guided
import problem_memory
import qualification
from evaluate_conversations import CASES, COPYING, INTRO, LEADS
from evaluate_guided import send
from tools import update_lead_profile


class ProblemMemoryTests(TestCase):
    def setUp(self):
        self.chat, self.state = agent.new_conversation()
        self.state.update(guided=True, voice_trial=True)
        for p in (patch("timing.today", return_value=date(2026, 12, 17)),
                  patch("agent.call_ollama", side_effect=TimeoutError("secret detail"))):
            self.model = p.start()
            self.addCleanup(p.stop)

    def say(self, text):
        self.model.reset_mock()
        reply = send(self.chat, self.state, text)
        self.assertLessEqual(self.model.call_count, 1)
        self.assertNotIn("secret detail", reply)
        return reply

    def replay(self, name, n=None):
        return [self.say(t) for t in CASES[name][:n]]

    def test_compound_evidence_and_outcome_during_timeout(self):
        replies = self.replay("combined message")
        self.assertIn("main interest", replies[0])
        self.assertIn("Analytics", replies[1])
        self.assertIn("Workflow Engine", replies[1])
        self.assertIn("connectors", replies[3])
        self.assertIn("don't confirm", replies[4])
        self.assertIn("largest drop", replies[5])
        self.assertIn("July to September 2027", replies[-2])
        self.assertIn("3/6", replies[-1])
        self.assertEqual(self.state["intended_users"], 10)
        self.assertTrue(qualification.confirmed(self.state))
        for note in self.state["needs"]:
            self.assertIn(note.evidence, COPYING + " Also, " + LEADS)

    def test_correction_removes_recommendation_and_invalidates_decisions(self):
        self.replay("separate messages", 8)
        self.assertTrue(qualification.confirmed(self.state))
        self.assertEqual(len(self.state["needs"]), 2)
        correction = self.say("Remove the file copying issue.")
        self.assertIn("Please review", correction)
        self.assertIn("Analytics only", correction)
        for key in ("lead_score", "assigned_pe", "booking_offered", "confirmed_profile"):
            self.assertNotIn(key, self.state)
        self.assertNotIn("copying", self.say("Can you recap our goals?"))
        advice = self.say("How would this help us?").split("Please review")[0]
        self.assertIn("Analytics", advice)
        self.assertNotIn("Workflow Engine", advice)
        self.say("Analytics only")
        self.assertEqual(self.state["product_context"], problem_memory.ANALYTICS)
        self.assertFalse(qualification.confirmed(self.state))

    def test_new_session_and_tool_replacement_discard_context(self):
        self.replay("combined message")
        self.assertFalse(problem_memory.current(agent.new_conversation()[1]))
        update_lead_profile(self.state, use_case="Compare repeat purchases across stores")
        self.assertFalse(qualification.confirmed(self.state))
        self.assertNotIn("needs", self.state)
        self.assertNotIn("files", self.say("How can Analytics help us?"))

    def test_focus_answers_one_product(self):
        self.replay("combined message", 2)
        reply = self.say("How would Analytics help us?")
        self.assertIn("closed sales", reply)
        self.assertNotIn("Workflow Engine", reply)

    def test_do_not_summarize_negation_questions_or_terms_as_agreed_goals(self):
        self.say(INTRO)
        for prefix in ("We don't need ", "We’re not interested in ", "Can it handle ",
                       "Confirm. ", "No interest in ", "Price for ten seats. "):
            self.assertIsNone(problem_memory.capture(self.state, prefix + COPYING + " Also, " + LEADS))
            self.assertFalse(self.state.get("needs"))

    def test_repeated_counts_are_not_a_date(self):
        self.replay("combined message", 3)
        reply = self.say("100 but 10 people will use the solution.")
        self.assertIn("When", reply)
        self.assertEqual(self.state["intended_users"], 10)
        self.assertNotIn("timeline", self.state["lead_profile"])

    def test_speech_homophone_is_not_conversion_evidence(self):
        self.assertFalse(problem_memory.detect("We want to analyze lead conversations"))
        self.assertTrue(problem_memory.detect("We want to analyze lead conversions"))

    def test_evidence_tampering_invalidates_snapshot(self):
        self.replay("combined message")
        self.state["needs"] = self.state["needs"][:1]
        self.assertFalse(qualification.confirmed(self.state))

    def test_trace_distinguishes_failures_without_raw_data(self):
        for error, expected in ((TimeoutError(), "timeout after 3s"),
                                (ConnectionRefusedError(), "Ollama connection refused"),
                                (http.client.HTTPException("private"), "Ollama HTTP error"),
                                (json.JSONDecodeError("private", "private", 0), "invalid JSON"),
                                (ValueError("private"), "invalid model response")):
            self.assertEqual(guided.failure_reason(error, 3), expected)
        self.say("Analytics")
        self.assertIn("timeout after 3s", self.state["last_wording"])
