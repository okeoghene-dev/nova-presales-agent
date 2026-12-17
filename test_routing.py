"""Routing regressions with misleading model proposals, offline recovery and real policy."""
from datetime import date
import unittest
from unittest.mock import patch

import agent
import main_voice
import tools
from config import BOTH
from test_interpretation import model_turn
from test_nova import ANALYTICS, WORKFLOW, batch, call, turn

OPENING = "Tell me aout both o them"
FOCUS = ("okay let´s talk about the analytics tool, we would like to properly measure "
         "our leads to sales conversions.")
HEADCOUNT = "we have 100 people in total but only 10 sales people will need this tool."
PRICE = "I would like to see the pricing first."


class RoutingTests(unittest.TestCase):
    def setUp(self):
        clock = patch("timing.today", return_value=date(2026, 12, 15))
        clock.start()
        self.addCleanup(clock.stop)
        self.chat, self.state = agent.new_conversation()

    def say(self, text, *responses):
        return turn(self.chat, self.state, text, *responses)

    def test_powershell_conversation(self):
        for offline in (False, True):
            with self.subTest(offline=offline):
                self.chat, self.state = agent.new_conversation()

                def send(text, proposal):
                    return self.say(text, *([] if offline else [proposal]))

                intro = send(OPENING, model_turn("question", product_interest=BOTH, topics=["pricing"]))
                self.assertIn("Workflow Engine", intro)
                self.assertIn("Analytics", intro)
                self.assertNotIn("$", intro)
                self.assertNotIn("lead_profile", self.state)
                self.say("tell me about both of them.")
                goal = send(FOCUS, model_turn(use_case="measure our leads to sales conversions"))
                self.assertIn("percentage of leads", goal)
                self.assertNotIn("salesperson", goal)
                self.assertIn("100 employees", send(HEADCOUNT, model_turn(company_size="10")))
                self.assertIn("April to June 2027", send("by q2 actually", model_turn(timeline="q2")))
                price = send(PRICE, model_turn("handoff"))
                self.assertIn("$89 per user", price)
                self.assertIn("$890 per month", price)
                self.assertNotIn("$49", price)
                self.assertNotIn("$890", main_voice.spoken_reply(self.state, price))
                self.assertNotIn("budget_signal", self.state["lead_profile"])
                self.assertNotIn("escalated", self.state)
                self.assertNotIn("lead_score", self.state)
                self.assertEqual(self.state["product_context"], BOTH)
                self.assertIn("Please review", self.say("no budget now"))

    def test_short_omissions_and_typo_recovery(self):
        for phrase, target in [("tell both them", BOTH), ("tell me abot anlytics", ANALYTICS),
                               ("workflw engine", WORKFLOW)]:
            chat, state = agent.new_conversation()
            reply = turn(chat, state, phrase, model_turn("unclear"))
            self.assertEqual(state.get("product_context"), target, phrase)
            self.assertNotIn("Choose a product", reply)
            self.assertNotIn("lead_profile", state)

    def test_model_can_resolve_a_grounded_indirect_selection(self):
        reply = self.say("Could we look at the one with the dashbords?",
                         model_turn("overview", product_interest=ANALYTICS))
        self.assertIn("Loomstack Analytics", reply)
        self.assertEqual(self.state["product_context"], ANALYTICS)
        self.assertNotIn("lead_profile", self.state)

    def test_uncertain_product_gets_a_friendly_question(self):
        for text, guess in [("Tell me about that one", ANALYTICS), ("Tell me about both teams", BOTH),
                            ("the one with dashboards", WORKFLOW)]:
            reply = self.say(text, model_turn("overview", product_interest=guess))
            self.assertIn("didn't quite catch", reply)
            self.assertIn("Workflow Engine, Analytics or both", reply)
            self.assertNotIn("product_context", self.state)
        self.assertNotIn("Choose a product first", tools.search_knowledge_base({}, "pricing"))

    def test_prices_before_product_then_short_selection(self):
        self.assertIn("Which prices", self.say(PRICE, model_turn("handoff")))
        self.assertIn("$89", self.say("Analytics"))
        self.assertNotIn("escalated", self.state)
        self.assertNotIn("lead_profile", self.state)

    def test_price_request_cannot_become_funding_or_escalation(self):
        self.say("Workflow")
        for text, proposal in [
            ("I'd like pricing first", model_turn(budget_signal="pricing", budget_group="provided")),
            ("Can you show me the prices?", model_turn("handoff")),
            ("Show pricing", batch(call("escalate_to_human", reason="wants a human"))),
            ("What does it cost?", batch(call("escalate_to_human", reason="sales requested"))),
        ]:
            reply = self.say(text, proposal)
            self.assertIn("$49", reply)
            self.assertNotIn("escalated", self.state)
            self.assertNotIn("lead_profile", self.state)

    def test_tool_requires_prospect_evidence(self):
        command = call("escalate_to_human", reason="Please let me speak to a person")
        for text in (None, PRICE, "I don't want a human", "We need sales data", "Do you have human support?",
                     "Show pricing before I talk to a person", "We contact sales reps through our CRM"):
            self.assertNotEqual(agent.execute_tool_call(command, self.state, text), tools.ESCALATION)
        self.assertNotEqual(tools.escalate_to_human(self.state, "human please"), tools.ESCALATION)
        self.assertNotIn("escalated", self.state)
        self.assertNotIn("escalation_reason", self.state)

    def test_explicit_human_request_still_works(self):
        for text, responses in [("Can I speak to a sales rep?", [model_turn("handoff")]),
                                ("Please connect me with a person", []),
                                ("Human please", [model_turn("unclear")])]:
            chat, state = agent.new_conversation()
            self.assertIn("No human has been notified", turn(chat, state, text, *responses))
            self.assertTrue(state["escalated"])

    def test_focus_changes_and_comparison(self):
        self.say("Both")
        self.assertIn("learn from your data", self.say("Let's talk about Analytics"))
        self.say(FOCUS)
        self.assertNotIn("$49", self.say(PRICE))
        self.assertIn("$49", self.say("What does Workflow Engine cost?"))
        self.assertNotIn("$49", self.say(PRICE))
        comparison = self.say("prices for both?")
        self.assertIn("$49", comparison)
        self.assertIn("$89", comparison)
        self.say("only Workflow Engine")
        self.assertNotIn("$89", self.say(PRICE))
        self.assertEqual(self.state["product_context"], WORKFLOW)

    def test_estimate_uses_seat_minimum_and_skips_custom_tier(self):
        self.say("Analytics")
        self.say("100 employees, 2 users")
        self.assertIn("$445 per month", self.say(PRICE))
        self.say("100 users")
        self.assertNotIn("estimate is", self.say(PRICE))
