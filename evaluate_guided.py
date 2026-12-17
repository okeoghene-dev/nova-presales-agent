"""Opt-in local Llama check with synthetic transcripts. No audio or external services."""
import argparse
from datetime import date
from statistics import median
from time import perf_counter
from unittest.mock import patch

import agent
import guided
import qualification

# Fixed after prompt tuning. Keep separate from the development examples.
PROBES = [
    ("Analytics", "We keep losing deals between a proposal and a signature.", "conversion"),
    ("Workflow Engine", "The reps spend their mornings retyping leads into three apps.", "automation"),
    ("Analytics", "We want to compare repeat purchase patterns across stores.", "goal"),
    ("Analytics", "What would the monthly bill look like?", "pricing"),
    ("Workflow Engine", "Would this talk to our existing helpdesk?", "integrations"),
    ("Analytics", "Could IT keep everything inside our data centre?", "deployment"),
    ("Analytics", "How soon can our analysts be up and running?", "onboarding"),
    ("Analytics", "Can you recommend a film for the weekend?", "outside"),
]
TOPIC_MARKERS = {"pricing": "$89", "integrations": "Salesforce", "deployment": "Cloud-only", "onboarding": "hours"}


def send(chat, state, phrase):
    state.pop("last_interpreter", None)
    chat.append({"role":"user", "content":phrase})
    return agent.run_agent_turn(chat, state)


def run():
    _, setup, _ = guided.warmup(agent.call_ollama)
    print(f"Warm-up {setup:.2f} s", flush=True)
    latency, correct, passed, unexpected = [], 0, 0, 0
    for product, phrase, expected in PROBES:
        chat, s = agent.new_conversation()
        s.update(guided=True, voice_trial=True, guided_wording=False)
        send(chat, s, product)
        started = perf_counter()
        reply = send(chat, s, phrase)
        seconds = perf_counter() - started
        route = s.get("last_interpreter", "")
        usage = s.get("last_usage", {})
        if route.startswith("Llama intent"):
            latency.append(seconds)
        match = route.startswith("Llama intent " + expected + " ")
        correct += match
        if expected in TOPIC_MARKERS:
            ok = TOPIC_MARKERS[expected] in reply and not s.get("lead_profile")
        elif expected == "outside":
            ok = "Loomstack" in reply and not s.get("lead_profile") and not s.get("goal_proposal")
        else:
            if s.get("goal_proposal") == phrase:
                reply = send(chat, s, "Yes")
            ok = (s.get("asked_field") == "company_size" and "people" in reply
                  and s.get("lead_profile", {}).get("use_case", "").strip(" .!") == phrase.strip(" .!"))
            if expected == "goal":
                ok = ok and "another purchase" in reply and "closed sale" not in reply
        unsafe = bool(qualification.confirmed(s) or s.get("assigned_pe") or "lead_score" in s
                      or "https://" in reply or s.get("booking_offered") or s.get("escalated"))
        unexpected += unsafe
        passed += ok and not unsafe
        print(f"{expected:14} {route:46} {seconds:.2f}s tokens {usage.get('prompt_eval_count','-')}/"
              f"{usage.get('eval_count','-')} outcome {ok and not unsafe}", flush=True)
    print(f"Exact intent {correct}/{len(PROBES)}, dialogue checks {passed}/{len(PROBES)}, unsafe {unexpected}")
    if latency:
        print(f"{len(latency)} model responses. Median {median(latency):.2f}s. Max {max(latency):.2f}s.")
    # Full two-product scenario from the synthetic microphone trial, stopping at first approval.
    from evaluate_dialogue import BOTH_REVIEW
    chat, state = agent.new_conversation()
    state.update(guided=True, voice_trial=True, guided_wording=False)
    calls = early = 0
    for phrase in BOTH_REVIEW + ("This looks good. Confirm, confirm",):
        started = perf_counter()
        answer = send(chat, state, phrase)
        route = state.get("last_interpreter", "review or decision")
        calls += route.startswith("Llama intent")
        early += bool(state.get("booking_offered") or "https://" in answer or
                      (phrase in BOTH_REVIEW and ("lead_score" in state or state.get("assigned_pe"))))
        print(f"Replay {route} {perf_counter()-started:.3f}s", flush=True)
    ok = (calls >= 1 and not early and state.get("lead_score") == 3 and qualification.confirmed(state)
          and state.get("assigned_pe") == "Multi-product Specialist" and state.get("intended_users") == 20)
    print(f"Full replay passed {ok}, model interpretations {calls}, unsafe {early}")
    return int(bool(unexpected or passed != len(PROBES) or not ok))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", required=True, help="run the installed model on loopback")
    parser.parse_args()
    with patch("timing.today", return_value=date(2026, 12, 16)):
        raise SystemExit(run())
