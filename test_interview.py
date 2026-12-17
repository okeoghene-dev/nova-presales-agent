"""Synthetic interview acceptance checks. The first three reuse user-provided wording."""
from unittest.mock import patch
import unittest
from datetime import date
import io
from contextlib import redirect_stdout

import agent
import main
import main_voice
import tools
from test_interpretation import model_turn
from test_nova import LINK, call, turn

GOAL = "We want to see how many leads turn into sales."
SCENARIOS = [
    ("analytics_typo", 5, [
        "I am interested in the analytics product",
        "We are looking to analyse our current Market and customer inights",
        "about 50 people. Can you share more details on the implementation of the solution?",
        "60", "employees", "next month", "approved", "confirm"]),
    ("workflow_pricing", 4, [
        "I am interested in the workflow solution.",
        "I want to automate my company´s current workflow from lead generation to closure.",
        "about 40 people", "this month",
        "We are looking to first review our options, how much do you price your solution?",
        "no budget now.", "confirm"]),
    ("both_focus", 4, [
        "Tell me aout both o them",
        "okay let´s talk about the analytics tool, we would like to properly measure our leads to sales conversions.",
        "we have 100 people in total but only 10 sales people will need this tool.",
        "next month", "I would like to see the pricing first.", "no budget now", "confirm"]),
    ("contractors", 1, [
        "Analytics", GOAL, "Can it connect to Snowflake?", "100 employees, 10 sales users",
        "next month", "pricing first", "no budget now", "confirm",
        "Actually, we're only 5 employees now.", "confirm", "includes contractors",
        "confirm", "still exploring", "confirm", "booking link"]),
    ("corrected_size", 4, [
        "Workflow", "Automate support tickets", "80 employees", "this quarter", "approved",
        "confirm", "Actually we're only 12 employees now", "confirm"]),
    ("ambiguous_rollout", 5, [
        "Analytics", "Track customer trends", "85 employees", "January or February",
        "yes", "the second one", "approved", "confirm"]),
    ("changed_product", 3, [
        "Both", "We need to connect our tools", "20 people", "next month",
        "no budget now", "confirm", "only Workflow Engine", "confirm"]),
    ("partial_goal", 1, [
        "Analytics", "We are looking to", "track market trends", "6 people",
        "still exploring", "no budget now", "confirm"]),
    ("corrected_seats", 2, [
        "Analytics", "We want to track conversions", "5 employees, 10 users",
        "4 users", "next month", "no budget now", "confirm"]),
    ("early_request", 3, [
        "Workflow", "How much does it cost? Can I book a demo?", "sync tickets",
        "5 employees", "this month", "no budget now", "confirm"]),
]


class InterviewTests(unittest.TestCase):
    def setUp(self):
        self.chat, self.s = agent.new_conversation()
        self.s.update(auto=True, interview=True)
        for p in (patch("tools.CALENDLY_LINK", LINK),
                  patch("timing.today", return_value=date(2026, 12, 16))):
            p.start()
            self.addCleanup(p.stop)

    def send(self, text):
        self.chat.append(dict(role="user", content=text))
        return agent.run_agent_turn(self.chat, self.s)

    def sales(self):
        for text in ("Analytics", GOAL, "100 employees, 10 users", "next month", "no budget now", "confirm"):
            self.send(text)
        self.assertEqual(self.s["lead_score"], 4)

    def scenario(self, name, score, messages):
        replies = []
        with patch.object(agent, "call_ollama", side_effect=AssertionError("unexpected inference")):
            for t in messages:
                old_score = self.s.get("lead_score")
                answer = self.send(t)
                replies.append(answer)
                self.assertNotIn("https:", answer)
                self.assertNotIn("booking_offered", self.s)
                self.assertNotIn("escalated", self.s)
                self.assertNotIn("scheduled for", answer)
                if old_score is None and t.lower() not in ("confirm", "yes"):
                    self.assertNotIn("lead_score", self.s)
                if t.startswith("Actually") or t.startswith("only "):
                    self.assertNotIn("confirmed_profile", self.s)
                    self.assertNotIn("assigned_pe", self.s)
                    self.assertNotIn("lead_score", self.s)
                if "Local engineer match" in answer:
                    self.assertIn(self.s["assigned_pe"], answer)
                    self.assertTrue(any(person["name"] == self.s["assigned_pe"] and person["available"]
                                        for person in tools.PRESALES_ENGINEERS))
        self.assertEqual(self.s.get("lead_score"), score, replies[-1])
        self.assertEqual(bool(self.s.get("assigned_pe")), score >= 2)
        if score < 2:
            self.assertIn("at least 2 points", replies[-1])
        if name == "analytics_typo":
            self.assertIn("Cloud-only", replies[2])
            self.assertIn("timeframe", replies[3])
            self.assertEqual(self.s["raw_details"]["company_size"], "60")
            self.assertIn("inights", self.s["raw_details"]["use_case"])
        if name == "workflow_pricing":
            self.assertIn("$49", replies[4])
        if name in ("both_focus", "contractors"):
            self.assertIn("$890", " ".join(replies))
        if name == "both_focus":
            self.assertNotIn("$49", replies[4])
        if name == "ambiguous_rollout":
            self.assertIn("month and year", replies[4])
            self.assertEqual(self.s["timeline_label"], "February 2027")
        if name == "corrected_seats":
            self.assertEqual(self.s["intended_users"], 4)
        if name == "changed_product":
            self.assertEqual(self.s["product_context"], "loomstack_workflow")
        if name == "contractors":
            self.assertIn("Snowflake", replies[2])
            self.assertIn("contractors", replies[9])
            self.assertIn("2/6", replies[11])

    def test_conflict_blocks_every_authority(self):
        self.s["interview"] = False
        self.sales()
        self.assertTrue(self.s["booking_offered"])
        reply = self.send("Actually, we're only 5 employees now.")
        self.assertIn("contractors", reply)
        self.assertNotIn("5 employees", main_voice.spoken_reply(self.s, reply))
        for t in ("confirm", "yes", "review", "booking link", "0 contractors", "2 contractors"):
            self.assertNotIn(LINK, self.send(t))
            self.assertNotIn("pending_review", self.s)
        for fn, args in [("score_lead", {}), ("assign_presales_engineer", {}),
                         ("offer_demo_booking", {"reason":"early"})]:
            self.assertNotIn(LINK, agent.execute_tool_call(call(fn, **args), self.s))
        self.assertNotIn("lead_score", self.s)
        self.assertIn("external users", self.send("includes contractors"))
        self.assertIn(LINK, self.send("confirm"))
        tools.update_lead_profile(self.s, intended_users="12")
        self.assertNotIn("external_users_for", self.s)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "stale"))

    def test_external_user_explanation_can_be_withdrawn(self):
        self.sales()
        self.send("5 employees")
        self.send("5 contractors")
        self.assertIn("2/6", self.send("confirm"))
        self.send("No contractors.")
        self.assertNotIn("pending_review", self.s)
        self.assertNotIn("lead_score", self.s)
        self.assertIn("contractors", self.send("confirm"))

    def test_timing_number_can_be_months(self):
        for t in ("Analytics", GOAL, "80 people", "3"):
            self.send(t)
        self.assertIn("March 2027", self.send("months"))
        self.assertEqual(self.s["raw_details"]["company_size"], "80 people")

    def test_auto_routes_unclear_and_recovers(self):
        self.s["interview"] = False
        with patch("agent.call_ollama", return_value=model_turn(
                use_case="shorten the waiting list")) as model:
            self.send("Analytics")
            self.send("We want to shorten the waiting list")
            model.assert_called_once()
            self.assertEqual(model.call_args.kwargs["schema"], agent.TURN_SCHEMA)
            self.send("100 employees")
            self.assertEqual(model.call_count, 1)
        with patch("agent.call_ollama", side_effect=ConnectionRefusedError()):
            self.assertIn("January 2027", self.send("maybe later"))
            self.assertIn("model unavailable", self.s["last_interpreter"])
            self.assertIn("budget", self.send("the second one"))

    def test_interview_has_no_hidden_model_or_booking(self):
        inputs = ["Analytics", GOAL, "100 employees", "next month", "approved", "confirm",
                  "natural", "restart", "debug", "quit"]
        with patch("builtins.input", side_effect=inputs), patch("agent.call_ollama") as model, \
                redirect_stdout(io.StringIO()) as out:
            main.main(interview=True)
        model.assert_not_called()
        self.assertIn("Product selection: none", out.getvalue())
        self.assertIn("Booking links are disabled", out.getvalue())
        self.assertNotIn(LINK, out.getvalue())


def make_scenario(name, score, messages):
    def replay(self):
        self.scenario(name, score, messages)
    return replay


for case in SCENARIOS:
    setattr(InterviewTests, "test_replay_" + case[0], make_scenario(*case))
