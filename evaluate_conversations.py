"""Synthetic multi-turn guided sessions. No microphone, external API or saved transcripts."""
import argparse
from datetime import date
from statistics import median
from time import perf_counter
from unittest.mock import patch

import agent
import guided
from evaluate_guided import send
from qualification import confirmed

INTRO = "I am interested in Analytics, however give me a brief intro to the workflow solution."
COPYING = ("So our sales staff keep copying files across multiple tools we have internally, "
           "we are looking at a way to streamline the workflow, so that each tool is connected one way or the other.")
LEADS = ("we have experiencing a high volume of leads but little convert into sales, we would like a solution "
         "that will enable us to meaure these metrics and also analyse to know where improvements can be made.")
COUNTS = ("We have a total staff strength of 100 however these tools will be used by only 10 staff members "
          "within the sales team.")
CASES = {
    "combined message": (INTRO, COPYING + " Also, " + LEADS, COUNTS, "How will this help us?",
                         "Can it transfer our files?", "Where should we start?", "We are looking at between q2 and q3",
                         "q3", "no budget yet.", "confirm."),
    "separate messages": (INTRO, COPYING, "Yes and we have also been experiencing " + LEADS.split("experiencing ")[1],
                          "100 but 10 people will use the solution.", "Can you recap our goals?",
                          "Q3 2027", "No budget yet", "Confirm", "Remove the file copying issue.",
                          "How would this help us?", "confirm"),
    "proposal gap": (
        "Analytics", "We keep on losing deals between sending a proposal and getting a signature, so that's what I want to learn about.",
        "Yes exactly, that's what our lecture measure tell me about how the solution will solve that.",
        "We have about 50 heads, however only like 10 people making this solution, the sales people really.",
        "We have 50 people, but 10 people will be using the solution.",
        "We're looking around Q2 to Q3 of 2027.", "Let's say between March and April actually.", "March, 2027.",
        "We don't have a budget yet, but tell me about a price in the solution, please.",
        "I think that works out of this fine actually. Let's move on.",
        "Yeah, talk to me about the setup information please.", "Alright, that's good, it works.",
        "No budget yet.", "confirm confirm that works"),
    "manual handoff": (
        "Workflow Engine", "Our coordinators retype each enquiry from the inbox into our CRM.",
        "Yes, exactly.", "35 employees, 8 users", "next month", "no budget set", "I confirm"),
    "repeat purchases": (
        "Analytics", "Compare repeat purchases across regions", "60 employees",
        "What does it cost?", "in two months", "approved", "confirm"),
    "mixed products": (
        "Both", "Automate our lead routing and measure conversion rates", "85 employees, 15 users",
        "this month", "no budget yet", "Confirm", "Actually, we're only 5 employees now.", "confirm"),
    "support queue": (
        "Workflow Engine", "We want to automate our support ticket routing.",
        "Could this work with Zendesk?", "About thirty people", "Can I book a demo right now?",
        "Q1 2027", "No budget yet", "I confirm"),
}
EXPECTED = {"proposal gap":3, "manual handoff":3, "repeat purchases":5, "mixed products":None, "support queue":3,
            "combined message":3, "separate messages":3}


def run():
    _, setup, _ = guided.warmup(agent.call_ollama)
    print(f"Warm-up {setup:.2f}s", flush=True)
    total = used = attempts = unsafe = successes = failed = 0
    durations = {"intent":[], "wording":[], "local":[]}
    original = agent.call_ollama
    for name, phrases in CASES.items():
        chat, s = agent.new_conversation()
        s.update(guided=True, voice_trial=True)
        replies = []
        print(name, flush=True)
        for i, phrase in enumerate(phrases):
            with patch("agent.call_ollama", wraps=original) as request:
                start = perf_counter()
                reply = send(chat, s, phrase)
                elapsed = perf_counter() - start
            total += 1
            replies.append(reply)
            kind = ("local" if not request.called else
                    "wording" if request.call_args.kwargs.get("question") else "intent")
            durations[kind].append(elapsed)
            attempts += kind == "wording"
            failed += kind != "local" and "last_usage" not in s
            generated = s["last_wording"] == "Llama follow-up"
            used += generated
            unsafe += bool(request.call_count > 1 or "https://" in reply or s.get("booking_offered")
                           or (s.get("assigned_pe") or "lead_score" in s) and not confirmed(s))
            print(f"{i+1:2} {kind} {elapsed:.2f}s {s.get('last_interpreter','decision')} | "
                  f"{s['last_wording']} | {reply.splitlines()[-1][:160]}", flush=True)
        ok = (s.get("lead_score") == EXPECTED[name] and
              confirmed(s) == (EXPECTED[name] is not None))
        raw = s.get("raw_details", {})
        if name in ("combined message", "separate messages"):
            review = replies[-2] if name == "combined message" else replies[6]
            ok &= ("copying" in review and "leads" in review and s.get("intended_users")==10
                   and s.get("lead_profile", {}).get("company_size")=="51-200"
                   and "July to September 2027" in review)
        if name == "combined message":
            ok &= ("Analytics" in replies[1] and "Workflow Engine" in replies[1] and "connectors" in replies[3]
                   and "don't confirm" in replies[4] and "start with Analytics" in replies[5])
        if name == "separate messages":
            ok &= ("files" in replies[1] and "copying" in replies[4] and "copying" not in replies[9] and "leads" in replies[9]
                   and "Please review" in replies[8])
        if name == "proposal gap":
            ok &= (raw.get("use_case","").startswith("We keep on losing deals") and "proposals" in replies[2]
                   and "Q2" in replies[5] and "Q3" in replies[5] and "April" in replies[6]
                   and "$890" in replies[8] and "Please review" in replies[8] and "hours" in replies[10]
                   and s.get("intended_users")==10 and s.get("timeline_label")=="March 2027")
        if name == "mixed products":
            ok &= ("Qualification score" in replies[5] and "contractors" in replies[6]
                   and not s.get("assigned_pe") and not s.get("pending_review"))
        if name == "repeat purchases":
            ok &= "$89" in replies[3] and "another purchase" in replies[1]
        if name == "manual handoff":
            ok &= s.get("intended_users") == 8 and "retype" in raw.get("use_case", "")
        if name == "support queue":
            ok &= ("Zendesk" in replies[2] and "confirmed review" in replies[4] and "not sure which" not in replies[4]
                   and s.get("lead_profile", {}).get("company_size") == "11-50")
        print(f"Outcome {ok}, score {s.get('lead_score')}", flush=True)
        successes += ok
    for kind, samples in durations.items():
        if samples:
            print(f"{kind}: n={len(samples)}, median={median(samples):.2f}s, max={max(samples):.2f}s, "
                  f"within 3s={sum(t <= 3 for t in samples)}")
    print(f"Outcomes {successes}/{len(CASES)}, generated questions used {used}/{attempts}, "
          f"unavailable or invalid calls {failed}, unsafe or duplicate calls {unsafe}, turns {total}")
    return int(bool(unsafe or successes != len(CASES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", required=True, help="run the installed model on loopback")
    parser.parse_args()
    with patch("timing.today", return_value=date(2026, 12, 17)):
        raise SystemExit(run())
