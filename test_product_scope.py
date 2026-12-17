"""Multi-product conversations, lost goal regressions and console commands."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import agent
import main
import tools
from config import BOTH, PRESALES_ENGINEERS
from test_interpretation import model_turn
from test_nova import ANALYTICS, LINK, WORKFLOW, call, turn

GENERAL = "I am interested in automation generally"
SPECIFIC = "I would like to automate our workflow between our tools inhouse."
BOTH_REQUEST = "I would like to explore both actually"


class ProductScopeTests(unittest.TestCase):
    def setUp(self):
        self.chat, self.state = agent.new_conversation()
        url = patch.object(tools, "CALENDLY_LINK", LINK)
        url.start()
        self.addCleanup(url.stop)

    def say(self, text, *responses):
        return turn(self.chat, self.state, text, *responses)

    def prepare_review(self):
        self.say(BOTH_REQUEST)
        self.say(SPECIFIC)
        self.say("40 people")
        self.say("next month")
        review = self.say("approved")
        self.assertIn("Workflow Engine and Loomstack Analytics", review)
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "early"))

    def test_replay_goal_with_mistaken_overview_label(self):
        self.say("workflow engine")
        overview = model_turn("overview", product_interest=WORKFLOW)
        hint = self.say(GENERAL, overview)
        self.assertIn("Which tools", hint)
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        reply = self.say(SPECIFIC, overview)
        self.assertIn("people", reply)
        self.assertNotIn("accomplish", reply)
        self.assertEqual(self.state["raw_details"]["use_case"], SPECIFIC.rstrip("."))
        self.assertNotIn("goal_hint", self.state)

    def test_goal_recovery_without_model(self):
        self.say("Workflow")
        self.say(GENERAL)
        self.assertIn("people", self.say(SPECIFIC))
        self.assertEqual(self.state["product_context"], WORKFLOW)

    def test_both_requests_and_punctuated_exit_in_console(self):
        output = io.StringIO()
        with patch("builtins.input", side_effect=[BOTH_REQUEST, "I want to learn about both products.",
                                                 "exit."]), redirect_stdout(output), \
                patch.object(agent, "call_ollama") as model:
            main.main()
            model.assert_not_called()
        text = output.getvalue()
        self.assertIn("Loomstack Workflow Engine", text)
        self.assertIn("Loomstack Analytics", text)
        self.assertIn("For example", text)
        self.assertNotIn("Which product", text)
        self.assertTrue(main.exit_requested(" Quit! "))
        self.assertFalse(main.exit_requested("exit criteria"))

    def test_pair_spellings_and_single_turn_discovery(self):
        for phrase in ("both", "Workflow Engine and Analytics", "Compare Analytics and Workflow",
                       "I am interested in both Workflow and Analytics"):
            with self.subTest(phrase=phrase):
                c, s = agent.new_conversation()
                turn(c, s, phrase)
                self.assertEqual(s["product_context"], BOTH)
                self.assertNotIn("lead_profile", s)
        self.say("Both. We want to automate orders and track sales", model_turn(
            use_case="automate orders and track sales", product_interest=BOTH))
        self.assertEqual(self.state["product_context"], BOTH)
        self.assertEqual(self.state["raw_details"]["use_case"], "automate orders and track sales")

    def test_semantic_pair_selection_without_product_names(self):
        reply = self.say("Could you walk me through your entire lineup?",
                         model_turn("overview", product_interest=BOTH))
        self.assertEqual(self.state["product_context"], BOTH)
        self.assertIn("Workflow Engine", reply)
        self.assertIn("Analytics", reply)

    def test_comparison_then_focused_question_retains_selection(self):
        self.say("both")
        reply = self.say("prices for both?", model_turn("overview", product_interest=BOTH))
        self.assertIn("$49", reply)
        self.assertIn("$89", reply)
        self.assertNotIn("lead_profile", self.state)
        focused = self.say("What does Analytics cost?", model_turn("question", topics=["pricing"],
                                                                   product_interest=ANALYTICS))
        self.assertIn("$89", focused)
        self.assertNotIn("$49", focused)
        self.assertEqual(self.state["product_context"], BOTH)
        self.assertNotIn("question_product", self.state)
        again = self.say("integrations")
        self.assertIn("HubSpot", again)
        self.assertIn("Snowflake", again)

    def test_qualified_pair_requires_one_engineer_covering_both(self):
        self.prepare_review()
        reply = self.say("confirm")
        self.assertIn("4/6", reply)
        self.assertIn(PRESALES_ENGINEERS[1]["name"], reply)
        self.assertEqual(reply.count(LINK), 1)
        self.state["assigned_pe"] = PRESALES_ENGINEERS[0]["name"]
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "wrong match"))

    def test_no_partial_coverage_when_specialist_unavailable(self):
        self.prepare_review()
        with patch.dict(PRESALES_ENGINEERS[1], available=False):
            reply = self.say("confirm")
            self.assertIn("No available engineer", reply)
            self.assertNotIn(LINK, reply)
            self.assertNotIn("assigned_pe", self.state)

    def test_scope_change_revokes_old_authority(self):
        self.prepare_review()
        self.say("confirm")
        reply = self.say("only Workflow Engine")
        self.assertEqual(self.state["product_context"], WORKFLOW)
        self.assertIn("Please review", reply)
        self.assertNotIn(LINK, reply)
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn("assigned_pe", self.state)
        self.assertIn(PRESALES_ENGINEERS[0]["name"], self.say("confirm"))
        self.say("both")
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "stale"))

    def test_no_silent_switch_on_both_teams_or_model_request(self):
        self.say("Workflow")
        self.say("We want to connect both teams", model_turn(use_case="connect both teams",
                                                            product_interest=BOTH))
        self.assertEqual(self.state["product_context"], WORKFLOW)
        self.say("both")
        agent.execute_tool_call(call("identify_product_context", product_key=WORKFLOW),
                                self.state, "I want both products")
        self.assertEqual(self.state["product_context"], BOTH)
