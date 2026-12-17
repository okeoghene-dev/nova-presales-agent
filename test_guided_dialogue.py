"""Whole-turn checks for controlled questions, mixed replies and fallback."""
from datetime import date
import unittest
from unittest.mock import patch

import agent
import guided
import main
import qualification
import timing
from evaluate_conversations import CASES, EXPECTED
from evaluate_guided import send
from test_guided import answer


def completion(text):
    return {"done_reason":"stop", "message":{"role":"assistant", "content":text}, "eval_count":4}


def synthetic(messages, **options):
    if options.get("question"):
        return completion({
            "What would you like to": " automate first" if "automate" in messages[1]["content"] else " measure",
            "How many people work":" at your company",
            "When would you like to":" launch",
            "When are you hoping to":" get started",
            "Do you have a":" budget in mind",
            "Have you set a":" budget yet",
        }[messages[-1]["content"]])
    return answer("automation" if "retype" in messages[1]["content"] else "conversion")


class GuidedDialogueTests(unittest.TestCase):
    def setUp(self):
        for p in (patch("timing.today", return_value=date(2026, 12, 17)),
                  patch("agent.call_ollama", side_effect=synthetic)):
            self.model = p.start()
            self.addCleanup(p.stop)
        self.reset()

    def reset(self):
        self.chat, self.state = agent.new_conversation()
        self.state.update(guided=True, voice_trial=True)

    def say(self, text):
        self.model.reset_mock()
        out = send(self.chat, self.state, text)
        self.assertLessEqual(self.model.call_count, 1)
        self.assertFalse(self.state.get("booking_offered"))
        self.assertNotIn("https://", out)
        return out

    def test_multi_turn(self):
        for name, phrases in CASES.items():
            with self.subTest(case=name):
                self.reset()
                for phrase in phrases:
                    result = self.say(phrase)
                    if "lead_score" in self.state:
                        self.assertTrue(qualification.confirmed(self.state))
                    if phrase == "confirm confirm that works":
                        self.assertIn("3/6", result)
                        self.model.assert_not_called()
                    if phrase == "Can I book a demo right now?":
                        self.assertIn("confirmed review", result)
                        self.assertNotIn("not sure which", result)
                        self.assertNotIn("clarification", self.state)
                        self.model.assert_not_called()
                self.assertEqual(self.state.get("lead_score"), EXPECTED[name])
                if name == "mixed products":
                    self.assertNotIn("assigned_pe", self.state)

    def test_timeout_preserves_proposal_then_answers_question(self):
        self.model.side_effect = TimeoutError()
        text = CASES["proposal gap"]
        replies = [self.say(t) for t in text]
        self.assertIn("proposals sent", replies[2])
        self.assertIn("deals signed", replies[2])
        self.assertIn("50 employees", replies[3])
        self.assertIn("Q2 2027", replies[5])
        self.assertIn("Q3 2027", replies[5])
        self.assertNotIn("January", replies[5])
        self.assertIn("March to April", replies[6])
        self.assertIn("$890", replies[8])
        self.assertIn("Please review", replies[8])
        self.assertIn("hours", replies[10])
        self.assertNotIn("Please review", replies[10])
        self.assertEqual(self.state["raw_details"]["use_case"], text[1])
        self.assertIn("3/6", replies[-1])

    def test_indirect_example_does_not_confirm(self):
        self.say("Analytics")
        self.say("Deals keep dying before signature.")
        self.say("How would that help?")
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        self.assertIn("goal_proposal", self.state)
        self.say("No")
        self.assertNotIn("goal_proposal", self.state)

    def test_constrained_live_wording(self):
        self.assertIn("What would you like to measure?", self.say("Analytics"))
        self.assertEqual(self.state["last_wording"], "Llama follow-up")
        self.say("Track conversions")
        self.assertEqual(self.model.call_args.kwargs["schema"], guided.SCHEMA)
        self.assertIn("When would you like to launch?", self.say("50 employees, 10 users"))
        req = self.model.call_args
        self.assertNotIn("50 employees", str(req))
        self.assertNotIn("Track conversions", str(req))
        self.assertEqual(req.kwargs["timeout"], guided.SHORT_TIMEOUT)
        self.assertIn("budget in mind?", self.say("March 2027"))
        self.assertIn("Please review", self.say("no budget yet"))
        self.model.assert_not_called()
        self.assertIn("3/6", self.say("Confirm, confirm that works!"))
        self.model.assert_not_called()

    def test_wrong_subject_or_unsafe_question_never_reaches_reply(self):
        for invalid in [completion(" book a demo"), completion(" launch with Alex"),
                        completion(" spend a budget"), completion(" launch? I confirmed it"),
                        completion(" launch on Tuesday"), completion(" launch\n"),
                        dict(completion(" launch"), done_reason="length"),
                        {"message":{"content":" launch", "role":"assistant", "tool_calls":[{}]}, "done_reason":"stop"},
                        TimeoutError()]:
            with self.subTest(invalid=invalid):
                self.reset()
                self.model.side_effect = synthetic
                self.say("Analytics")
                self.say("Track conversions")
                self.model.side_effect = [invalid]
                self.assertIn("When would you like to start?", self.say("80 employees"))
                self.assertEqual(self.state["asked_field"], "timeline")
                self.assertNotIn("timeline", self.state["lead_profile"])
                self.assertIn("Python", self.state["last_wording"])

    def test_seats_are_provisional(self):
        for decision in ("yes", "no", "12 users"):
            self.reset()
            self.say("Analytics")
            self.say("Track conversions")
            self.say(CASES["proposal gap"][3])
            self.assertNotIn("intended_users", self.state)
            self.say(decision)
            self.assertEqual(self.state.get("intended_users"), {"yes":10, "no":None, "12 users":12}[decision])
            self.assertEqual(self.state["asked_field"], "timeline")

    def test_range_choices_retain_shared_year(self):
        self.say("Analytics")
        self.say("Track conversions")
        self.say("50 employees")
        self.say("Q2 to Q3 of 2028")
        self.assertNotIn("timeline", self.state["lead_profile"])
        self.assertIn("April to June 2028", self.say("the earlier one"))
        self.assertIn("March 2028", self.say("Between March and April 2028"))
        self.assertIn("April 2028", self.say("April"))
        self.assertFalse(timing.calendar_window("December to March 2028").group)

    def test_confirmation_remains_narrow(self):
        self.assertTrue(main.exit_requested("Exits."))
        for phrase in ("confirm confirm that works?", "confirm, that works except for the budget",
                       "No, confirm confirm that works", "that works", "yes exactly"):
            self.assertFalse(agent.is_affirmation(phrase))
