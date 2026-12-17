"""Fixed-date regressions for rollout interpretation and conversational recovery."""

from datetime import date
import unittest
from unittest.mock import patch

import agent
import main_voice
import timing
import tools
from test_interpretation import model_turn
from test_nova import LINK, turn

DECEMBER = date(2026, 12, 15)
GOAL = ("Let us talk about the automation first, We are looking to automate our workflow "
        "from our in house tools to our ERP.")
COUNTS = ("We are looking at roughly a team of 100 across the entire company but we have "
          "40 Sales people that will be using this solution.")


class TimingTests(unittest.TestCase):
    def setUp(self):
        for p in (patch("timing.today", return_value=DECEMBER), patch.object(tools, "CALENDLY_LINK", LINK)):
            p.start()
            self.addCleanup(p.stop)
        self.chat, self.s = agent.new_conversation()

    def say(self, text, *responses):
        return turn(self.chat, self.s, text, *responses)

    def start(self):
        self.say("Tell me about both")
        self.say(GOAL)
        self.assertIn("When would you like to start", self.say("100"))

    def test_december_replay_with_unhelpful_model(self):
        self.say("Tell me about both")
        self.say(GOAL, model_turn(use_case="automate our workflow from our in house tools to our ERP"))
        reply = self.say(COUNTS, model_turn(company_size="40", size_group="11-50"))
        self.assertIn("100 employees", reply)
        self.assertIn("40 people", reply)
        self.assertEqual(self.s["lead_profile"]["company_size"], "51-200")
        self.assertEqual(self.s["intended_users"], 40)
        self.assertNotIn("40", main_voice.spoken_reply(self.s, reply))
        reply = self.say("in the start of Q1", model_turn(timeline="Q1", timeline_group="this_year"))
        self.assertIn("January 2027", reply)
        self.assertIn("budget", reply)
        self.assertEqual(self.s["lead_profile"]["timeline"], "next_month")
        self.assertNotIn("lead_score", self.s)
        review = self.say("approved")
        self.assertIn("in the start of Q1 (January 2027)", review)
        self.assertIn("Intended users: 40", review)
        self.assertIn("5/6 (hot)", self.say("confirm"))

    def test_offline_december_replay(self):
        self.say("Tell me about both")
        self.say(GOAL)
        self.assertIn("40 people", self.say("100 employees, 40 sales users"))
        self.say(COUNTS)
        self.assertIn("January 2027", self.say("start of q1."))
        self.assertEqual(self.s["raw_details"]["company_size"], "100")
        self.assertEqual(self.s["intended_users"], 40)

    def test_department_only_needs_company_total(self):
        self.say("Workflow")
        self.say("automate lead routing")
        reply = self.say("We have 40 sales people that need these automationsolution.",
                         model_turn(company_size="40", size_group="11-50"))
        self.assertIn("40 intended users", reply)
        self.assertIn("whole company", reply)
        self.assertNotIn("company_size", self.s["lead_profile"])
        self.assertIn("When would you like to start", self.say("100"))
        self.assertEqual(self.s["intended_users"], 40)
        self.assertEqual(self.s["lead_profile"]["company_size"], "51-200")

    def test_quarter_boundaries(self):
        for at, text, label, group in [
                (DECEMBER, "Q4", "October to December 2026", "this_quarter"),
                (DECEMBER, "Q1", "January to March 2027", "this_quarter"),
                (DECEMBER, "We may start in Q1", "January to March 2027", "this_quarter"),
                (DECEMBER, "mid-Q1", "February 2027", "this_quarter"),
                (DECEMBER, "end of Q1 2027", "March 2027", "this_quarter"),
                (DECEMBER, "end of next quarter", "March 2027", "this_quarter"),
                (DECEMBER, "start of the first quarter", "January 2027", "next_month"),
                (DECEMBER, "early Q1 2028", "January 2028", "exploring"),
                (date(2027, 1, 5), "start of Q1", "January 2027", "immediate"),
                (date(2027, 3, 31), "start of Q2", "April 2027", "next_month"),
                (date(2027, 7, 1), "Q1", "January to March 2028", "this_year"),
                (date(2027, 9, 30), "start of Q4", "October 2027", "next_month")]:
            with self.subTest(at=at, text=text):
                self.assertEqual(timing.calendar_window(text, at), timing.Window(group, label))

    def test_date_relative_month_answers(self):
        for text, label in [("January", "January 2027"), ("in 3 months", "March 2027"),
                            ("in three months' time", "March 2027"), ("Apr 2027", "April 2027")]:
            self.assertEqual(timing.calendar_window(text).label, label)

    def test_unclear_timing_then_second_choice(self):
        self.start()
        reply = self.say("maybe after that", model_turn("unclear"))
        self.assertIn("January 2027", reply)
        self.assertIn("March 2027", reply)
        self.assertNotIn("When would you like to start", reply)
        self.assertIn("March 2027", self.say("the second one"))
        self.assertNotIn("clarification", self.s)
        self.assertNotIn("profile_confirmed_by_user", self.s)

    def test_use_the_prospects_own_choices(self):
        self.start()
        reply = self.say("January or February")
        self.assertIn("January or February", reply)
        self.assertNotIn("March", reply)
        self.assertNotIn("February", main_voice.spoken_reply(self.s, reply))
        self.assertIn("February 2027", self.say("the second one"))

    def test_conditional_and_repeated_unclear_replies(self):
        self.start()
        reply = self.say("when procurement approves")
        self.assertIn("January 2027", reply)
        self.assertIn("month and year", self.say("2026 Q1"))
        self.assertNotIn("timeline", self.s["lead_profile"])
        self.assertIn("January 2027", self.say("start of Q1", model_turn("thanks")))

    def test_uncertain_model_cannot_guess_an_urgency_group(self):
        self.start()
        reply = self.say("maybe later", model_turn("unclear", timeline="maybe later", timeline_group="immediate"))
        self.assertNotIn("timeline", self.s["lead_profile"])
        self.assertIn("three months", reply)

    def test_reroute_yes_and_accept_named_month(self):
        self.start()
        first = self.say("Q1 or Q2", model_turn(timeline="Q1", timeline_group="immediate"))
        self.assertIn("more than one", first)
        self.assertNotIn("timeline", self.s["lead_profile"])
        second = self.say("yes")
        self.assertIn("month and year", second)
        self.assertNotIn("lead_score", self.s)
        self.assertIn("budget", self.say("January"))
        self.assertEqual(self.s["timeline_label"], "January 2027")

    def test_clarification_is_relative_to_session_date(self):
        with patch("timing.today", return_value=date(2027, 9, 30)):
            self.start()
            reply = self.say("maybe later")
            self.assertIn("October 2027", reply)
            self.assertIn("December 2027", reply)
            self.assertNotIn("January", reply)

    def test_explicit_past_cannot_be_overridden_by_model(self):
        self.start()
        self.say("this month")
        self.say("approved")
        self.say("confirm")
        reply = self.say("start of Q1 2026", model_turn(timeline="Q1", timeline_group="next_month"))
        self.assertIn("already passed", reply)
        self.assertNotIn("timeline", self.s["lead_profile"])
        self.assertNotIn("lead_score", self.s)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "stale"))
        self.assertIn("January 2027", self.say("first"))

    def test_fiscal_quarter_requires_month(self):
        self.start()
        reply = self.say("start of fiscal Q1")
        self.assertIn("fiscal year", reply)
        self.assertNotIn("timeline", self.s["lead_profile"])

    def test_user_count_edit_revokes_review(self):
        self.start()
        self.say("start of Q1")
        self.say("approved")
        self.assertIn(LINK, self.say("confirm"))
        tools.update_lead_profile(self.s, intended_users="40")
        self.assertNotIn("confirmed_profile", self.s)
        self.assertNotIn("lead_score", self.s)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "stale"))
