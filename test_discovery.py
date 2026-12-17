"""Conversation regressions, including a console replay with Ollama unavailable."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import agent
import main
import tools
from test_nova import ANALYTICS, LINK, WORKFLOW, batch, call, final, turn

GOAL = "We are looking to analyse our current Market and customer inights"


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.chat, self.state = agent.new_conversation()
        url = patch.object(tools, "CALENDLY_LINK", LINK)
        url.start()
        self.addCleanup(url.stop)

    def say(self, text, *responses):
        return turn(self.chat, self.state, text, *responses)

    def test_powershell_replay(self):
        for opening in ["I am interested in the analytics product", "Loomstack analytics"]:
            with self.subTest(opening=opening):
                out = io.StringIO()
                replies = [opening, GOAL, "what? I already said so.", "60", "this quarter",
                           "approved", "confirm", "quit"]
                with patch("builtins.input", side_effect=replies), redirect_stdout(out), \
                     patch.object(agent, "call_ollama", side_effect=ConnectionRefusedError()):
                    main.main()
                transcript = out.getvalue()
                self.assertEqual(transcript.count("What would you like to learn from your data?"), 1)
                self.assertEqual(transcript.count("dashboards"), 1)
                self.assertIn("recorded your use case", transcript)
                self.assertIn("Use case: " + GOAL, transcript)
                self.assertIn("5/6 (hot)", transcript)
                self.assertNotIn("$89", transcript)
                self.assertNotIn("Snowflake", transcript)

    def test_split_goal_and_early_yes(self):
        self.say("Analytics")
        for piece in ["We are looking to", "analyse our current Market and", "yes"]:
            self.assertIn("Go on", self.say(piece))
            self.assertNotIn("pending_review", self.state)
            self.assertNotIn("lead_score", self.state)
        self.assertIn("people", self.say("customer inights"))
        self.assertEqual(self.state["lead_profile"]["use_case"], GOAL)

    def test_extend_goal_after_followup(self):
        self.say("Analytics")
        self.say("We are looking to analyse our current Market")
        self.say("and customer inights")
        review = self.say("60 employees, budget approved, this quarter")
        self.assertIn(GOAL, review)
        self.assertNotIn("lead_score", self.state)

    def test_out_of_order_fields_and_different_headcount(self):
        self.say("Loomstack Analytics")
        self.assertIn("accomplish", self.say("budget approved and this quarter"))
        self.assertIn("people", self.say("customer insights"))
        self.assertIn("Please review", self.say("about 60"))
        self.assertIn("5/6", self.say("confirm"))
        self.assertNotIn(LINK, self.say("Actually, 5 people"))
        self.assertNotIn("assigned_pe", self.state)
        self.assertIn("3/6", self.say("confirm"))

    def test_free_form_first_turn_and_minimum(self):
        draft = self.say("Analytics. We have 60 employees and want to analyse customer insights "
                         "this quarter with budget approved.")
        self.assertIn("before the final review", draft)
        self.assertIn("Use case: want to analyse customer insights", draft)
        self.assertNotIn("pending_review", self.state)
        self.assertIn("Please review", self.say("review"))
        self.assertIn("5/6", self.say("yes"))

    def test_product_question_interrupts_without_becoming_a_goal(self):
        self.say("Analytics")
        self.assertIn("$89", self.say("how much does that cost?"))
        self.assertNotIn("lead_profile", self.state)
        self.say("customer insights")
        reply = self.say("what integrations do you have?")
        self.assertIn("Snowflake", reply)
        self.assertNotIn("how many people", reply)
        self.assertEqual(self.state["raw_details"], {"use_case": "customer insights"})
        self.assertIn("When would you like to start", self.say("60"))

    def test_adjacent_questions_and_numerical_replies(self):
        self.say("Analytics")
        self.say("reporting")
        self.say("60")
        self.assertIn("budget", self.say("as soon as possible"))
        self.assertIn("Please review", self.say("5000"))
        self.assertEqual(self.state["raw_details"]["company_size"], "60")
        self.assertEqual(self.state["raw_details"]["budget_signal"], "5000")

    def test_switch_clears_unfinished_goal(self):
        self.say("Workflow")
        self.say("We want to automate")
        self.say("Analytics")
        self.assertEqual(self.state["product_context"], ANALYTICS)
        self.say("market analysis")
        self.assertEqual(self.state["raw_details"]["use_case"], "market analysis")

    def test_irrelevant_model_lookup_is_suppressed(self):
        self.say("Analytics")
        reply = self.say("60 of us", batch(call("search_knowledge_base", query="integrations"),
                         call("update_lead_profile", company_size="60")), final("invented"))
        self.assertNotIn("Snowflake", reply)
        self.assertIn("accomplish", reply)
        self.assertEqual(self.state["raw_details"], {"company_size": "60"})

    def test_model_failure_preserves_existing_progress(self):
        self.say("Analytics")
        self.say("customer insights")
        reply = self.say("Can you clarify this?", ConnectionRefusedError())
        self.assertIn("Ollama", reply)
        self.assertEqual(self.state["product_context"], ANALYTICS)
        self.assertIn("When would you like to start", self.say("60"))

    def test_goal_with_topic_verb_is_not_a_product_question(self):
        self.say("Workflow")
        reply = self.say("integrate Salesforce")
        self.assertNotIn("HubSpot", reply)
        self.assertIn("people", reply)

    def test_question_and_discovery_in_one_message(self):
        self.say("Analytics")
        reply = self.say("We want to track market trends. We have 60 people. How much does that cost?")
        self.assertIn("$89", reply)
        self.assertIn("When would you like to start", reply)
        self.assertEqual(self.state["raw_details"]["use_case"], "We want to track market trends")

    def workflow_to_budget(self):
        opening = self.say("I am interested in Loomstack Workflow Engine.")
        self.assertIn("without writing code", opening)
        goal = "I want to automate my company´s current workflow from lead generation to closure."
        reply = self.say(goal)
        self.assertIn("leads", reply)
        self.assertNotIn("without writing code", reply)
        self.assertIn("When would you like to start", self.say("about 40 people"))
        self.assertIn("budget", self.say("this month"))
        return goal.rstrip(".")

    def test_workflow_introductions_without_model(self):
        for text in ("I am interested in the workflow solution.", "Workflow solution",
                     "I'm interested in your workflow tool", "Tell me about Workflow Engine"):
            with self.subTest(text=text):
                self.chat, self.state = agent.new_conversation()
                intro = self.say(text)
                self.assertIn("Loomstack Workflow Engine", intro)
                self.assertIn("CRM", intro)
                self.assertEqual(self.state["product_context"], WORKFLOW)
                self.assertNotIn("lead_profile", self.state)
                self.assertNotIn("$49", intro)

    def test_workflow_pricing_and_no_budget_replay(self):
        goal = self.workflow_to_budget()
        price = self.say("We are looking to first review our options, how much do you price your solution?")
        self.assertIn("$49", price)
        self.assertIn("$129", price)
        self.assertNotIn("?", price)
        self.assertNotIn("budget_signal", self.state["lead_profile"])
        review = self.say("no budget now.")
        self.assertIn("Please review", review)
        self.assertIn("Budget: no budget now", review)
        self.assertNotIn("Have you set a budget", review)
        self.assertEqual(self.state["raw_details"], dict(use_case=goal, company_size="about 40 people",
                         timeline="this month", budget_signal="no budget now"))
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn(LINK, review)
        self.assertIn("4/6 (hot)", self.say("confirm"))

    def test_negative_budget_variations_do_not_imply_a_start_date(self):
        for wording in ("no budget now", "no budget for now", "We have no funding yet",
                        "we don't have a budget yet", "we haven't set a budget",
                        "No budget at the moment", "no budget this month"):
            with self.subTest(wording=wording):
                self.chat, self.state = agent.new_conversation()
                self.say("Analytics")
                self.say("reporting")
                self.say("5")
                self.say(wording)
                self.assertNotIn("timeline", self.state["lead_profile"])
                self.assertEqual(self.state["raw_details"]["budget_signal"], wording)
                self.assertIn("Please review", self.say("exploring"))
                self.assertIn("1/6 (cold)", self.say("confirm"))

    def test_budget_change_clears_previous_outcome(self):
        self.workflow_to_budget()
        self.say("approved")
        self.assertIn(LINK, self.say("confirm"))
        review = self.say("no budget right now")
        self.assertIn("Please review", review)
        self.assertNotIn(LINK, review)
        for key in ("lead_score", "assigned_pe", "booking_offered", "confirmed_profile"):
            self.assertNotIn(key, self.state)

    def test_comparison_does_not_replace_business_goal(self):
        goal = self.workflow_to_budget()
        self.assertIn("$49", self.say("pricing first please"))
        reply = self.say("We are looking to first review our options. How much does it cost?")
        self.assertIn("$49", reply)
        self.assertNotIn("?", reply)
        self.assertEqual(self.state["raw_details"]["use_case"], goal)
        self.assertNotIn("budget_signal", self.state["lead_profile"])

    def test_budget_and_question_in_one_message(self):
        self.workflow_to_budget()
        reply = self.say("No budget now, what does it cost?")
        self.assertIn("$49", reply)
        self.assertIn("Budget: No budget now", reply)
        self.assertIn("Timeline: this month", reply)
        self.assertNotIn("lead_score", self.state)

    def test_product_and_goal_in_fragments(self):
        self.assertIn("Which product", self.say("I am interested in the"))
        self.assertIn("without writing code", self.say("workflow solution."))
        self.say("I want to automate")
        self.say("our current workflow")
        self.say("from lead generation to closure")
        self.assertEqual(self.state["raw_details"]["use_case"],
                         "I want to automate our current workflow from lead generation to closure")

    def test_workflow_as_common_noun_preserves_analytics(self):
        self.say("Analytics")
        self.say("I want to analyse our current workflow")
        self.assertEqual(self.state["product_context"], ANALYTICS)
        self.assertIn("without writing code", self.say("Switch to Workflow Engine"))
