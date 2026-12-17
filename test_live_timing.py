"""Replay the pricing and metrics transcript across routes. No external traffic."""
from datetime import date
import io
import json
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

import agent
import main
from qualification import lacks_funding
from test_interpretation import model_turn
from test_nova import LINK, final

GOAL = "I would like to know key sales metrics and what kind of customers convert"
PRICE = "let me see pricing."
BUDGET = "no budget set."


def label(code):
    return final(json.dumps({"answer":code}))


class TestLiveTiming(unittest.TestCase):
    def setUp(self):
        for p in (patch("tools.CALENDLY_LINK",LINK), patch("timing.today",return_value=date(2026,12,16))):
            p.start()
            self.addCleanup(p.stop)

    def transcript(self, messages, replies=(), **options):
        with patch("builtins.input",side_effect=[*messages,"quit"]), \
                patch.object(agent,"call_ollama", side_effect=replies) as model, \
                redirect_stdout(io.StringIO()) as out:
            main.main(**options)
        self.assertEqual(model.call_count, len(replies))
        return out.getvalue()

    def test_auto_interview_and_lean_get_original_goal_first_time(self):
        for settings, prefix in (({},[]),({"interview":True},[]),({},["lean"])):
            with self.subTest(settings=settings, prefix=prefix):
                output = self.transcript(prefix+["I would like to explore analytics",GOAL,"40","1 month.",
                                                 PRICE,BUDGET,"confirm"],**settings)
                self.assertIn("customer segments",output)
                self.assertNotIn("give me an example",output)
                self.assertIn("January 2027",output)
                self.assertIn("$89",output)
                self.assertIn("Budget: no budget set",output)
                self.assertIn("3/6 (warm)",output)
                self.assertNotIn("flagged",output)

    def test_natural_misclassified_price_stays_a_question(self):
        output=self.transcript(["natural","Analytics",GOAL,"40","1 month.",PRICE,BUDGET,"confirm"],
                [model_turn(use_case=GOAL),model_turn(company_size="40"),
                 model_turn(timeline="1 month"),model_turn("handoff"),model_turn(budget_group="provided")])
        self.assertIn("$89", output)
        self.assertIn("3/6 (warm)",output)
        self.assertNotIn("flagged",output)

    def test_yes_goal_is_never_confirmation(self):
        output=self.transcript(["Analytics","yes track lead conversions","debug","40","1 month.",
                                "let us see the prices","no budget has been set yet"], interview=True)
        self.assertIn("Use case: track lead conversions",output)
        self.assertIn("Confirmed: False",output)
        self.assertIn("$89",output)
        self.assertNotIn("Qualification score",output)

    def test_repeated_goal_does_not_replace_original(self):
        output=self.transcript(["Analytics",GOAL,"yes track lead conversions","track lead conversions",
                                "40","1 month",PRICE,BUDGET],interview=True)
        self.assertIn(GOAL+" and track lead conversions",output)
        self.assertNotIn("across all teams",output)

    def test_live_proposal_needs_timing_then_separate_profile_confirmation(self):
        output=self.transcript(["Analytics",GOAL,"40","We're in a hurry","debug","yes","debug",PRICE,BUDGET,"confirm"],
                [label("A"), label("A")],live_demo=True)
        self.assertIn("Llama suggested this month",output)
        self.assertIn("Timing group: unknown",output)
        self.assertIn("Timing group: immediate",output)
        self.assertEqual(output.count("Confirmed: False"),2)
        self.assertIn("4/6 (hot)",output)
        self.assertNotIn(LINK,output)

    def test_calendar_wins_even_with_wrong_label(self):
        output=self.transcript(["Analytics",GOAL,"40","1 month.",PRICE,BUDGET,"confirm"],
                [label("A"),label("D")],live_demo=True)
        self.assertIn("Using the local calendar check",output)
        self.assertIn("January 2027",output)
        self.assertIn("3/6 (warm)",output)

    def test_invalid_or_timed_out_model_never_invents_timing(self):
        for response in (TimeoutError(),final('{"answer":"A","score":6}'),label("invalid"),label("F")):
            with self.subTest(response=response):
                output=self.transcript(["Analytics",GOAL,"40","maybe later","debug","second","debug"],
                                       [label("A"),response],live_demo=True)
                self.assertIn("Timing group: unknown",output)
                self.assertIn("March 2027",output)
                self.assertNotIn("Qualification score",output)
                self.assertNotIn("invalid",output)

    def test_restart_rearms_one_live_turn_and_price_does_not_use_it(self):
        output=self.transcript(["Analytics",GOAL,"40",PRICE,"next month","restart",
                                "Analytics",GOAL,"40","in 3 months"],
                               [label("A"),label("B"),label("C")],live_demo=True)
        self.assertEqual(output.count("[Live check]"),2)
        self.assertIn("$89",output)

    def test_warm_failure_is_explicit(self):
        output=self.transcript([], [ConnectionRefusedError()],live_demo=True)
        self.assertIn("Warm-up failed",output)
        self.assertNotIn("Ready in",output)

    def test_only_negative_budget_variants_are_unfunded(self):
        for value in ("no budget set","no budget has been set yet","no funds allocated"):
            self.assertTrue(lacks_funding(value))
        self.assertFalse(lacks_funding("no budget limit"))
