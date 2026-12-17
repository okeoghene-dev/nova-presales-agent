"""One small local inference per demonstration, with a separate warm-up."""
import http.client
import json
import re
from time import perf_counter

from discovery import BUDGET, SIZE, USERS, is_question, topic_request
from qualification import meaningful, normalize_timeline
from timing import calendar_window
from tools import requests_person, update_lead_profile

LABELS = {"immediate": "immediate", "next month": "next_month", "two or three months": "this_quarter",
          "later": "this_year", "no deadline": "exploring", "unclear": None}
DISPLAY = {"immediate": "this month", "next month": "next month", "two or three months": "within three months",
           "later": "later than three months", "no deadline": "no deadline", "unclear": "unclear"}
CODES = {"A":"immediate", "B":"next month", "C":"two or three months", "D":"later",
         "E":"no deadline", "F":"unclear"}
SCHEMA = {"type":"object","properties":{"answer":{"type":"string","enum":list(CODES)}},
          "required":["answer"],"additionalProperties":False}
SYSTEM = """Choose the closest rollout time for the prospect's reply. Return one answer letter in JSON.
A = as soon as possible, now, urgent, this month
B = one month from today, next month, following month
C = two or three months
D = more than three months
E = no deadline, browsing, no rush
F = cannot tell or unrelated
Example: 'We need this yesterday' -> {"answer":"A"}"""
ERRORS = (OSError, http.client.HTTPException, ValueError)


def classify(call, text, warm=False):
    started = perf_counter()
    response = call([{"role":"system","content":SYSTEM},{"role":"user","content":text}],
                    schema=SCHEMA, limit=12, timeout=120 if warm else 15, keep_alive="10m")
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Invalid response")
    message = response.get("message")
    if (not isinstance(message, dict) or not isinstance(message.get("content"), str)
            or message.get("tool_calls") or message.get("role") != "assistant"):
        raise ValueError("Invalid classifier output")
    proposal = json.loads(message["content"])
    if (not isinstance(proposal, dict) or set(proposal) != {"answer"}
            or not isinstance(proposal["answer"], str) or proposal["answer"] not in CODES):
        raise ValueError("Unsupported timing group")
    return CODES[proposal["answer"]], perf_counter() - started, response


def timing_turn(state, text, call, affirmative):
    """None delegates to the offline dialogue. Only a scoped yes can accept a new inference."""
    pending = state.pop("rollout_proposal", None)
    if state.get("asked_field") != "timeline":
        return None
    if pending and affirmative:
        update_lead_profile(state, timeline=pending[0], timeline_group=pending[1])
        state["last_interpreter"] = "timing proposal accepted"
        return []
    if (state.get("live_attempted") or state.get("clarification") or affirmative
            or not meaningful(text) or len(text) > 160 or is_question(text)
            or topic_request(text) or requests_person(text) or SIZE.search(text) or USERS.search(text)
            or BUDGET.search(text) or re.fullmatch(r"\d+[.!]?", text)
            or re.search(r"\b(?:book|demo|price|pricing|budget|employees|confirm|review)\b", text, re.I)):
        return None
    state["live_attempted"] = True
    try:
        label, elapsed, data = classify(call, text)
    except ERRORS:
        state["live_trace"] = "No usable Llama response. Using local rules."
        return None
    state["last_usage"] = {k:data[k] for k in ("total_duration", "prompt_eval_count", "eval_count")
                           if type(data.get(k)) is int}
    trace = f"Llama suggested {DISPLAY[label]} in {elapsed:.2f} s."
    local = normalize_timeline(text)
    if local or calendar_window(text):
        state["live_trace"] = trace + (" Local timing agrees." if local and local == LABELS[label]
                                       else " Using the local calendar check.")
        update_lead_profile(state, timeline=text)
        state["last_interpreter"] = "Llama with calendar check"
        return []
    if not LABELS[label] or (label != "no deadline" and re.search(
            r"\b(?:not|never|don't|unsure|instead|or)\b", text, re.I)):
        state["live_trace"] = trace + " Timing still needs clarification."
        state["last_interpreter"] = "Llama with local clarification"
        return []
    state["live_trace"] = trace + " Awaiting your timing confirmation."
    state["last_interpreter"] = "Llama timing proposal"
    state["rollout_proposal"] = (text, LABELS[label])
    return [f"I take that to mean {DISPLAY[label]}. Is that right, or would you prefer a specific month?"]
