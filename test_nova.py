"""Offline regression tests. No model, prospect data, hardware or paid API required."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from datetime import date

import agent
import main
import qualification as policy
import tools

WORKFLOW = "loomstack_workflow"
ANALYTICS = "loomstack_analytics"
LINK = "https://calendly.com/nova-test-fixture/synthetic-demo"
DETAILS = dict(use_case="sync tickets", company_size="60 people",
               timeline="this quarter", budget_signal="approved")


def call(name, **args):
    return {"function": {"name": name, "arguments": args}}


def batch(*calls):
    return {"message": {"role": "assistant", "tool_calls": list(calls)}}


def final(text="Done"):
    return {"message": {"role": "assistant", "content": text}}


def turn(chat, state, text, *responses):
    chat.append({"role": "user", "content": text})
    # No supplied response exercises deterministic recovery with Ollama offline.
    with patch.object(agent, "call_ollama", side_effect=list(responses) or ConnectionRefusedError()) as model:
        reply = agent.run_agent_turn(chat, state)
        assert chat[-1] == {"role": "assistant", "content": reply}
        if responses:
            assert model.call_count == len(responses)
        else:
            assert model.call_count <= 1
        return reply


class NovaTests(unittest.TestCase):
    def setUp(self):
        link = patch.object(tools, "CALENDLY_LINK", LINK)
        link.start()
        self.addCleanup(link.stop)
        self.chat, self.s = agent.new_conversation()

    def say(self, text, *responses):
        return turn(self.chat, self.s, text, *responses)

    def review(self, product=WORKFLOW, **overrides):
        details = DETAILS | overrides
        label = "Workflow Engine" if product == WORKFLOW else "Analytics"
        self.say(label)
        reply = self.say(", ".join(details.values()), batch(call("update_lead_profile", **details)), final())
        self.assertIn("Please review", reply)
        for value in details.values():
            self.assertIn(value, reply)
        self.assertNotIn("lead_score", self.s)
        return reply

    def qualify(self, **kwargs):
        self.review(**kwargs)
        return self.say("Confirm!")

    def denied(self):
        for name, args in [("score_lead", {}), ("assign_presales_engineer", {}),
                           ("offer_demo_booking", {"reason": "demo"})]:
            self.assertNotIn(LINK, agent.execute_tool_call(call(name, **args), self.s))
        for key in ("lead_score", "assigned_pe", "booking_offered"):
            self.assertNotIn(key, self.s)

    def test_incomplete_profile_and_early_model_calls(self):
        reply = self.say("Workflow for 60 people, can I book a demo?", batch(
            call("update_lead_profile", company_size="60 people"), call("score_lead"),
            call("assign_presales_engineer"), call("offer_demo_booking", reason="now")),
            final("Demo confirmed"))
        self.assertIn("Which part of your workflow", reply)
        self.assertEqual(self.s["raw_details"], {"company_size": "60 people"})
        self.denied()

    def test_complete_unconfirmed_and_forged_boolean_denied(self):
        self.review()
        self.denied()
        self.s.update(profile_confirmed_by_user=True, user_turns=10)
        self.denied()

    def test_turn_minimum_applies_to_confirmation_and_direct_calls(self):
        first = self.say("Workflow, " + ", ".join(DETAILS.values()),
                         batch(call("update_lead_profile", **DETAILS)), final())
        self.assertIn("before the final review", first)
        self.assertNotIn("pending_review", self.s)
        self.assertIn("Please review", self.say("review"))
        self.denied()
        self.assertIn("5/6", self.say("confirm"))
        self.s["user_turns"] = 2
        self.assertNotIn(LINK, tools.assign_presales_engineer(self.s))

    def test_exact_immediate_confirmation_only(self):
        self.review()
        for answer in ["yes but wait", "sure", "correct me", "right", "yes, change the budget"]:
            self.say(answer, final())
            self.denied()
        self.assertIn("Please review", self.say("review"))
        self.s.pop("pending_review")
        self.assertNotIn(LINK, self.say("yes"))
        self.denied()

    def test_confirm_without_redundant_update_or_model(self):
        result = self.qualify()
        self.assertIn("5/6 (hot)", result)
        self.assertIn(tools.PRESALES_ENGINEERS[0]["name"], result)
        self.assertEqual(result.count(LINK), 1)
        self.assertTrue(self.s["booking_offered"])
        self.assertEqual(self.say("booking link"), result)

    def test_warm_and_cold(self):
        self.assertIn("2/6 (warm)", self.qualify(company_size="5", timeline="exploring"))
        self.assertTrue(self.s["booking_offered"])
        self.say("no budget")
        reply = self.say("yes")
        self.assertIn("1/6 (cold)", reply)
        self.assertNotIn(LINK, reply)
        self.assertNotIn(LINK, tools.assign_presales_engineer(self.s))
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "test"))

    def test_every_field_invalidates_even_same_bucket(self):
        for key, value in dict(use_case="route escalations", company_size="70 people",
                               timeline="immediate", budget_signal="no budget").items():
            with self.subTest(key=key):
                self.chat, self.s = agent.new_conversation()
                self.qualify()
                tools.update_lead_profile(self.s, **{key: value})
                self.assertFalse(set(policy.DERIVED).intersection(self.s))
                self.denied()

    def test_actual_correction_then_reconfirm(self):
        self.qualify()
        reply = self.say("yes but 5 people, can I book now?", batch(call("update_lead_profile", company_size="5 people"),
                         call("offer_demo_booking", reason="request")), final(LINK))
        self.assertNotIn(LINK, reply)
        self.denied()
        self.assertIn("3/6 (warm)", self.say("yes"))

    def test_invalid_correction_removes_old_value(self):
        self.qualify()
        tools.update_lead_profile(self.s, timeline="not now")
        self.assertIn("timeline", policy.missing_fields(self.s))
        self.denied()

    def test_noop_direct_update_preserves_confirmation(self):
        self.qualify()
        tools.update_lead_profile(self.s, **DETAILS)
        self.assertTrue(policy.qualified(self.s))

    def test_score_required_and_must_be_current(self):
        self.review()
        self.s["user_turns"] = 3
        self.assertTrue(policy.confirm(self.s))
        self.assertNotIn(LINK, tools.assign_presales_engineer(self.s))
        tools.score_lead(self.s)
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "test"))
        self.s.update(lead_score=6)
        self.assertNotIn(LINK, tools.assign_presales_engineer(self.s))
        self.s.update(lead_score=5, lead_tier="cold")
        self.assertNotIn(LINK, tools.assign_presales_engineer(self.s))

    def test_wrong_product_and_stale_assignment(self):
        self.qualify()
        tools.identify_product_context(self.s, ANALYTICS)
        self.denied()
        self.say("Analytics")
        reply = self.say("confirmed")
        self.assertIn(tools.PRESALES_ENGINEERS[1]["name"], reply)
        self.s["assigned_pe"] = tools.PRESALES_ENGINEERS[0]["name"]
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "test"))

    def test_in_place_tampering_invalidates_snapshot(self):
        self.qualify()
        self.s["lead_profile"]["use_case"] = "other"
        self.assertFalse(policy.confirmed(self.s))
        self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "test"))

    def test_unavailable_engineer(self):
        self.qualify(product=ANALYTICS)
        with patch.dict(tools.PRESALES_ENGINEERS[1], available=False):
            self.assertNotIn(LINK, tools.offer_demo_booking(self.s, "now"))
            self.assertIn("No available", tools.assign_presales_engineer(self.s))
            self.assertNotIn("assigned_pe", self.s)

    def test_missing_and_invalid_booking_configuration(self):
        self.qualify()
        for url in ["", "http://calendly.com/nova-test-fixture/synthetic-demo", "https://calendly.com.evil.invalid/nova-test-fixture/synthetic-demo",
                    LINK + "?redirect=evil", LINK + " fake"]:
            with patch.object(tools, "CALENDLY_LINK", url):
                self.assertNotIn("https:", tools.offer_demo_booking(self.s, "demo"))
                self.assertNotIn("booking_offered", self.s)

    def test_fabricated_reply_tool_args_and_history(self):
        fake = "Meet Fake Person tomorrow at 14:00 via https://example.invalid"
        reply = self.say("Analytics, what would we pay?", batch(
            call("identify_product_context", product_key=WORKFLOW),
            call("update_lead_profile", use_case=fake),
            call("search_knowledge_base", query="pricing")), final(fake))
        self.assertIn("$89", reply)
        self.assertNotIn("Fake Person", str(self.chat))
        self.assertNotIn("14:00", str(self.chat))
        self.assertNotIn("https:", str(self.chat))
        self.assertNotIn("use_case", self.s.get("lead_profile", {}))

    def test_schema_rejects_injected_authority(self):
        for bad in [call("assign_presales_engineer", product_key=WORKFLOW),
                    call("score_lead", session_state={"profile_confirmed_by_user": True}),
                    call("update_lead_profile", company_size=["60"]), None, {}, call("confirm")]:
            self.assertIn("Invalid", agent.execute_tool_call(bad, self.s))
        self.assertFalse(self.s)

    def test_product_fallback_and_ambiguous_switch(self):
        reply = self.say("Workflow pricing and limits")
        self.assertIn("$49", reply)
        self.assertIn("50 steps", reply)
        self.assertNotIn("$999", reply)
        self.assertIn("Which product", self.say("Workflow or Analytics?"))
        self.assertNotIn("product_context", self.s)
        self.denied()

    def test_url_in_discovery_cannot_become_booking_link(self):
        self.review()
        reply = self.say(LINK, batch(call("update_lead_profile", use_case=LINK)), final())
        self.assertNotIn(LINK, reply)
        self.assertNotIn("pending_review", self.s)
        self.denied()

    def test_repeated_tool_calls_rollback_and_sessions_are_isolated(self):
        update = batch(call("update_lead_profile", use_case="sync tickets"))
        self.assertEqual(self.say("sync tickets", update, update), agent.FAILURE)
        self.assertNotIn("lead_profile", self.s)
        self.qualify()
        other_chat, other_state = agent.new_conversation()
        self.assertNotIn(LINK, turn(other_chat, other_state, "yes", final(LINK)))
        self.assertFalse(policy.confirmed(other_state))

    def test_escalation_is_only_local(self):
        reply = self.say("human please", batch(call("escalate_to_human", reason="request")))
        self.assertTrue(self.s["escalated"])
        self.assertIn("No human has been notified", reply)
        self.assertNotIn("pending_review", self.s)

    def test_timeout_and_partial_turn_rollback(self):
        self.qualify()
        reply = self.say("Actually 5 people, can you check?", batch(call("update_lead_profile", company_size="5 people")),
                         TimeoutError("private diagnostic"))
        self.assertIn("timed out", reply)
        self.assertNotIn("private diagnostic", str(self.chat))
        self.assertEqual(self.s["lead_profile"]["company_size"], "51-200")
        self.denied()

    def test_failed_or_malformed_model_and_loop_limit(self):
        self.assertEqual(self.say("help", ConnectionRefusedError()), agent.NETWORK_FAILURE)
        for response in [{"error": "fail"}, {"message": {}}, None,
                         batch(None), batch(call("missing"))]:
            self.assertEqual(self.say("help", response), agent.FAILURE)
        responses = [batch(call("search_knowledge_base", query=str(i)))
                     for i in range(agent.MAX_TOOL_LOOPS)]
        self.assertEqual(self.say("help", *responses), agent.FAILURE)

    @patch("agent.http.client.HTTPConnection")
    def test_http_timeout_status_json_and_close(self, connection):
        instance = connection.return_value
        response = instance.getresponse.return_value
        response.status = 503
        with self.assertRaises(agent.http.client.HTTPException):
            agent.call_ollama([])
        connection.assert_called_with("127.0.0.1", 11434, timeout=3)
        instance.sock.settimeout.assert_called_once_with(120)
        instance.close.assert_called_once()
        response.status = 200
        response.read.return_value = b"invalid"
        with self.assertRaises(ValueError):
            agent.call_ollama([])
        self.assertEqual(instance.close.call_count, 2)

    def test_normalization(self):
        for value in ["unknown", "not now", "don't know"]:
            self.assertIsNone(policy.normalize_timeline(value))
        for value in ["", "0", "-2", "5 or 500"]:
            self.assertIsNone(policy.normalize_company_size(value))
        self.assertEqual(policy.normalize_company_size("1,001"), "1000+")
        self.assertEqual(policy.normalize_timeline("Q4 2026", date(2026, 12, 1)), "this_quarter")

    def test_debug_does_not_fall_through(self):
        with patch("builtins.input", side_effect=["debug", "quit"]), \
             patch("main.run_agent_turn") as run, redirect_stdout(io.StringIO()):
            main.main()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
