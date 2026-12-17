"""Exercise the same schema request, validation and policy used by the text and voice clients."""

import json
import unittest
from unittest.mock import patch

import agent
import interpretation as ai
import tools
from test_nova import LINK, final, turn

OPENING = "I would like to know more about the analytics product"
MIXED = "about 50 people. Can you share more details on the implementation of the solution?"


def model_turn(intent="discovery", **changes):
    result = dict.fromkeys(ai.PROPERTIES, "")
    result.update(intent=intent, topics=[])
    result.update(changes)
    return final(json.dumps(result))


class InterpretationTests(unittest.TestCase):
    def setUp(self):
        self.chat, self.state = agent.new_conversation()
        url = patch.object(tools, "CALENDLY_LINK", LINK)
        url.start()
        self.addCleanup(url.stop)

    def say(self, text, *responses):
        return turn(self.chat, self.state, text, *responses)

    def start(self):
        reply = self.say(OPENING)
        self.assertIn("dashboards", reply)
        self.assertIn("learn from your data", reply)
        self.assertNotIn("lead_profile", self.state)

    def test_powershell_sequence(self):
        self.start()
        # Even if the model overlooks headcount, preserve the explicit disclosure.
        reply = self.say(MIXED, model_turn("question", topics=["deployment"],
                                           use_case="implementation of the solution"))
        self.assertIn("Cloud-only", reply)
        self.assertIn("few hours", reply)
        self.assertNotIn("how many", reply)
        self.assertEqual(self.state["raw_details"], {"company_size": "about 50 people"})
        self.assertIn("welcome", self.say("Okay thank you."))
        self.assertIn("When would you like to start", self.say("60", model_turn(company_size="60")))
        reply = self.say("next month", model_turn(timeline="next month", timeline_group="next_month"))
        self.assertIn("next month", reply)
        self.assertNotIn("When would you like to start", reply)
        self.assertEqual(self.state["lead_profile"], {"company_size": "51-200", "timeline": "next_month"})
        self.assertNotIn("lead_score", self.state)

    def test_offline_transcript_recovery(self):
        self.start()
        self.assertIn("few hours", self.say(MIXED))
        self.say("Okay thank you.")
        self.say("60")
        self.say("soetime next month")
        self.assertIn("local fallback", self.state["last_interpreter"])
        self.assertEqual(self.state["raw_details"], {"company_size": "60", "timeline": "soetime next month"})

    def test_model_paraphrase_and_typo_map_to_guarded_score(self):
        self.start()
        self.say("compare churn", model_turn(use_case="compare churn"))
        self.say("about fifty people", model_turn(company_size="50", size_group="11-50"))
        reply = self.say("soetime next month", model_turn(timeline="next month", timeline_group="next_month"))
        self.assertIn("budget", reply)
        self.assertEqual(self.state["last_interpreter"], "Ollama structured interpretation")
        review = self.say("the purse strings are closed", model_turn(budget_group="unfunded"))
        self.assertIn("soetime next month", review)
        self.assertIn("11-50 people", review)
        self.assertIn("interpreted as no funding", review)
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "early"))
        self.assertIn("3/6 (warm)", self.say("confirm"))

    def test_semantic_only_phrase_not_in_regex(self):
        self.start()
        self.say("reporting", model_turn(use_case="reporting"))
        self.say("60", model_turn(company_size="60"))
        text = "once we flip the calendar page"
        self.assertIsNone(tools.normalize_timeline(text))
        reply = self.say(text, model_turn(timeline_group="next_month"))
        self.assertIn("budget", reply)
        self.assertEqual(self.state["lead_profile"]["timeline"], "next_month")
        self.assertEqual(self.state["raw_details"]["timeline"], text)
        self.assertIn("interpreted as next month", self.say("approved", model_turn(budget_signal="approved")))
        self.assertIn("5/6 (hot)", self.say("confirm"))
        self.say("we might just browse for a while", model_turn(timeline_group="exploring"))
        self.assertNotIn("assigned_pe", self.state)
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.state, "stale"))

    def test_disallowed_authority_and_classifications_rejected(self):
        self.start()
        for invalid in [dict(timeline_group="hot"), dict(confirmed=True), dict(lead_score=6),
                        dict(assigned_pe="Invented"), dict(topics=["book"]), dict(size_group="5000")]:
            with self.assertRaises(ValueError):
                ai.decode(model_turn(**invalid)["message"]["content"])
        self.say("hmm", model_turn(timeline_group="hot", lead_score=6))
        self.assertNotIn("lead_profile", self.state)
        self.assertNotIn("lead_score", self.state)

    def test_explicit_values_win_over_model_conflicts(self):
        self.start()
        self.say("5 people", model_turn(company_size="5", size_group="1000+"))
        self.say("next month", model_turn(timeline_group="immediate"))
        self.assertEqual(self.state["lead_profile"], {"company_size": "1-10", "timeline": "next_month"})
        self.say("no budget now", model_turn(timeline="now", timeline_group="immediate",
                                            budget_signal="budget", budget_group="provided"))
        self.assertEqual(self.state["lead_profile"]["timeline"], "next_month")
        self.assertEqual(self.state["raw_details"]["budget_signal"], "no budget now")

    def test_unsupported_invented_values_do_not_fill_fields(self):
        self.start()
        self.say("how does onboarding work?", model_turn("question", topics=["onboarding"],
                 timeline="next month", timeline_group="next_month", use_case="fake", company_size="900"))
        self.assertNotIn("lead_profile", self.state)
        self.assertNotIn("fake", str(self.chat))

    def test_tool_path_accepts_category_separately_from_raw_quote(self):
        self.start()
        request = {"function": {"name": "update_lead_profile",
                   "arguments": {"timeline": "after the month rolls over", "timeline_group": "next_month"}}}
        agent.execute_tool_call(request, self.state, "after the month rolls over")
        self.assertEqual(self.state["lead_profile"]["timeline"], "next_month")
        self.assertNotIn("lead_score", self.state)

    @patch("agent.http.client.HTTPConnection")
    def test_one_constrained_request_with_context(self, connection):
        self.start()
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(model_turn("question", topics=["implementation"],
                                                           company_size="50")).encode()
        self.chat.append({"role": "user", "content": MIXED})
        agent.run_agent_turn(self.chat, self.state)
        request = connection.return_value.request
        request.assert_called_once()
        data = json.loads(request.call_args.args[2])
        self.assertEqual(data["format"], ai.TURN_SCHEMA)
        self.assertNotIn("tools", data)
        context = json.loads(data["messages"][-1]["content"])
        self.assertEqual(context["latest_message"], MIXED)
        self.assertIn("learn from your data", context["last_reply"])
        self.assertIn("use_case", context["context"]["missing"])
        self.assertEqual(self.state["lead_profile"]["company_size"], "11-50")
