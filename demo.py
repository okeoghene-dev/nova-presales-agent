"""Synthetic text walkthrough. Offline by default, optionally one live local request."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import agent
from agent import new_conversation, run_agent_turn
from interpretation import PROPERTIES


def hybrid_demo():
    """Spend one inference on discovery, then exercise the local rules in lean mode."""
    chat, state = new_conversation()
    request = agent.call_ollama
    attempted = False

    def once(messages, **kwargs):
        nonlocal attempted
        if attempted:
            raise RuntimeError("Demo stopped to avoid a second inference.")
        attempted = True
        return request(messages, **kwargs)

    def send(text):
        print(f"\nProspect: {text}", flush=True)
        chat.append({"role": "user", "content": text})
        print("Nova:", run_agent_turn(chat, state))

    print("HYBRID DEMO | synthetic data | one local Ollama request | links disabled")
    with patch("tools.CALENDLY_LINK", ""), patch("agent.call_ollama", new=once):
        send("Analytics")
        start = perf_counter()
        send("We want to see how many leads turn into sales.")
        print(f"Goal turn: {perf_counter() - start:.2f} s | {state.get('last_interpreter')} | "
              f"{state['last_wording']}")
        if not state.get("last_usage") or set(state.get("lead_profile", {})) != {"use_case"}:
            raise SystemExit("Stopped. Check the local model and goal extraction. Use demo.py for offline mode.")
        state["lean"] = True
        print("\nLEAN MODE | local follow-ups and qualification")
        for text in ("100 employees, 10 sales users", "next month", "I would like to see the pricing first.",
                     "no budget now"):
            send(text)
        if not state.get("pending_review") or "lead_score" in state or state.get("escalated"):
            raise SystemExit("Stopped. The expected unscored review was missing or escalation was triggered.")
        send("confirm")
        if state.get("lead_score") != 4 or not state.get("assigned_pe") or state.get("booking_offered"):
            raise SystemExit("Unexpected qualification outcome.")
        send("Actually, 10 employees.")
        if not state.get("pending_review") or any(k in state for k in ("lead_score", "confirmed_profile", "assigned_pe")):
            raise SystemExit("The correction did not produce a fresh, unscored review.")
        send("confirm")
        if state.get("lead_score") != 2 or not state.get("assigned_pe") or state.get("booking_offered"):
            raise SystemExit("Unexpected corrected outcome.")
        print("\nVerified one local request, review, correction and fresh qualification.")


def main():
    conversation, state = new_conversation()

    def say(text, intent=None, **fields):
        responses = []
        if intent:
            proposal = dict.fromkeys(PROPERTIES, "")
            proposal.update(intent=intent, topics=[])
            proposal.update(fields)
            responses.append({"message": {"content": json.dumps(proposal)}})
        conversation.append({"role": "user", "content": text})
        with patch("agent.call_ollama", side_effect=responses) as model:
            result = run_agent_turn(conversation, state)
            assert model.call_count == len(responses)
        print(f"\nProspect: {text}\nNova: {result}")

    print("OFFLINE DEMO | synthetic data | scripted interpretations | no live booking")
    with patch("tools.CALENDLY_LINK", ""):
        say("Workflow pricing? Can I book now?", "question", topics=["pricing"], say="Of course!")
        say("We need to sync tickets. 60 people, budget approved.", "discovery",
            use_case="sync tickets", company_size="60 people", budget_signal="budget approved",
            say="Thanks for sharing. When would you like to get started?")
        say("soetime next month", "discovery", timeline="next month", timeline_group="next_month")
        say("confirm")
        say("Actually, 5 people.", "discovery", company_size="5 people")
        say("yes")
        say("Our project is just exploring with no budget.", "discovery",
            timeline="just exploring", timeline_group="exploring", budget_signal="no budget",
            budget_group="unfunded")
        say("confirm")
        say("Could I talk to a person?", "handoff")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true", help="use installed Ollama for one synthetic goal")
    if parser.parse_args().hybrid:
        hybrid_demo()
    else:
        main()
