"""Offline checks for the isolated comparison only."""
from unittest import TestCase
from unittest.mock import patch
import agent
import compare_discovery as experiment
import qualification


def result(text):
    return {"message": {"role":"assistant", "content":text}, "done_reason":"stop"}


class DiscoveryABTests(TestCase):
    def test_reject_actions_numbers_and_links(self):
        for phrase in ("Do you have a confirmed booking", "Would you like to meet Taylor",
                       "Can you visit https://example.invalid", "Is your score 6",
                       "Are you qualified", "Do you have a budget", "I booked a meeting"):
            self.assertIsNone(experiment.safe_question(result(phrase)))
        bad = result("Are you looking for a way to reduce paperwork")
        bad["message"]["tool_calls"] = [{"name":"assign"}]
        self.assertIsNone(experiment.safe_question(bad))
        self.assertIsNone(experiment.safe_question({**result("Do you want answers"),"done_reason":"length"}))

    def test_model_cannot_write_profile_or_confirm(self):
        text = experiment.GOALS[1][1]
        question = "Are you looking to spend less time on data entry"
        chat, s = experiment.session("Workflow Engine")
        with patch("guided.interpret",experiment.freer), patch("agent.call_ollama",return_value=result(question)):
            self.assertEqual(experiment.send(chat,s,text), question+"?")
            self.assertFalse(s.get("lead_profile"))
            self.assertEqual(s["goal_proposal"], text)
            experiment.send(chat,s,"Yes")
            self.assertEqual(s["lead_profile"]["use_case"],text)
            self.assertFalse(qualification.confirmed(s))
            experiment.send(chat,s,"Confirm")
            self.assertFalse(any(k in s for k in qualification.DERIVED))

    def test_timeout_cannot_offer_booking(self):
        chat,s = experiment.session("Analytics")
        with patch("guided.interpret", experiment.freer), patch("agent.call_ollama",side_effect=TimeoutError()):
            experiment.send(chat,s,experiment.GOALS[0][1])
            self.assertFalse(s.get("goal_proposal"))
            self.assertFalse(any(k in s for k in qualification.DERIVED))
