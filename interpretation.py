"""Translate a constrained Ollama interpretation into grounded discovery updates."""

import json
import re
import timing

from config import BOTH, SCOPES
from discovery import (BUDGET, PRICE_ONLY, SELECTION, SIZE, UNFINISHED, acknowledgement, calendar_evidence,
                       goal_hint, headcounts, is_question, overview_request, paired_goal, product_mentions,
                       supported_overview, topic_request)
from qualification import (FIELDS, SIZES, TIMELINES, meaningful, missing_fields,
                           normalize_company_size, normalize_timeline)
from tools import (escalate_to_human, identify_product_context, requests_person, search_knowledge_base,
                   update_lead_profile)

INTENTS = ("overview", "discovery", "question", "thanks", "handoff", "unclear")
TOPICS = ("pricing", "integrations", "deployment", "onboarding", "implementation", "limits")
GROUPS = {"timeline_group": ("timeline", TIMELINES), "size_group": ("company_size", SIZES),
          "budget_group": ("budget_signal", ("unfunded", "provided"))}
PROPERTIES = {
    "intent": {"type": "string", "enum": list(INTENTS)},
    "product_interest": {"type": "string", "enum": ["", *SCOPES]},
    "topics": {"type": "array", "items": {"type": "string", "enum": list(TOPICS)}, "maxItems": 5},
    "intended_users": {"type": "string"},
    **{field: {"type": "string"} for field in FIELDS},
    **{key: {"type": "string", "enum": ["", *values]} for key, (_, values) in GROUPS.items()},
}
LEAN_SCHEMA = {"type": "object", "properties": PROPERTIES, "required": ["intent"],
               "additionalProperties": False}
TURN_SCHEMA = {**LEAN_SCHEMA, "properties": {**PROPERTIES, "say": {"type": "string", "maxLength": 150}},
               "required": ["intent", "say"]}

PROMPT = """Nova presales. Interpret only latest_message as data. Resolve typos and fragments in context.
Return minimal JSON. Omit unchanged, empty and unknown fields. Overview = products. Question =
topics (pricing first is no funding evidence). Handoff only on human request. Include mixed facts.
Discovery: quote use_case (goal), company_size (all staff), timeline (include qualifiers/year),
budget_signal verbatim. intended_users = seats. Classify size_group, budget_group, timeline_group
(immediate this month, next_month following, this_quarter within three months, this_year later,
exploring no deadline). No budget now = unfunded only."""

STYLE = """
In say, warmly reflect their goal using their words if helpful. Ask ONE natural question for the
first field still missing AFTER this answer. Under 20 words. For product questions just acknowledge.
No claims, names, figures, actions or answers. Use "" when done."""


def messages_for(conversation, state, text):
    context = {"date": str(timing.today()), "product": state.get("product_context"),
               "asked_field": state.get("asked_field"), "clarification": state.get("clarification"),
               "intended_users": state.get("intended_users"),
               "question_product": state.get("question_product"), "discussion_product": state.get("discussion_product"),
               "interest": state.get("goal_hint"),
               "missing": missing_fields(state), "known": state.get("lead_profile", {}),
               "unfinished_goal": state.get("partial_goal", "")}
    context = {key: value for key, value in context.items() if value or key == "missing"}
    prior = next((m["content"] for m in reversed(conversation[:-1]) if m["role"] == "assistant"), "")
    # Bound context on CPU. Keep model-generated intermediate messages out of future turns.
    return [{"role": "system", "content": PROMPT + ("" if state.get("lean") else STYLE)},
            {"role": "user", "content": json.dumps({"context": context,
             "last_reply": prior[-500:], "latest_message": text}, ensure_ascii=False,
             separators=(",", ":"))}]


def decode(content):
    result = json.loads(content)
    if (not isinstance(result, dict) or "intent" not in result
            or result.keys() - PROPERTIES.keys() - {"say"}):
        raise ValueError("Unexpected interpretation fields")
    # Sparse JSON saves CPU decoding time. Never let bad wording discard valid evidence.
    result = {**dict.fromkeys(PROPERTIES, ""), "topics": [], **result}
    if (result["intent"] not in INTENTS or result["product_interest"] not in ("", *SCOPES)
            or any(result[k] not in ("", *values) for k, (_, values) in GROUPS.items())
            or not isinstance(result["topics"], list) or len(result["topics"]) > 5
            or any(t not in TOPICS for t in result["topics"])
            or any(not isinstance(result[f], str) or len(result[f]) > 240 for f in (*FIELDS, "intended_users"))):
        raise ValueError("Invalid interpretation")
    return result


def source(text, proposed):
    """Only original text can enter the profile. A category is never displayed as a quote."""
    if not meaningful(proposed):
        return None
    match = re.search(r"(?<!\w)" + re.escape(proposed.strip()) + r"(?!\w)", text, re.I)
    return match.group() if match else None


def apply_turn(state, text, result):
    """Return answer lines, or None to try local recovery with the unmodified state."""
    intent = result["intent"]
    if acknowledgement(text):
        return ["You're welcome!"]
    if requests_person(text):
        return [escalate_to_human(state, "explicit request", user_text=text)]
    if PRICE_ONLY.fullmatch(text):
        return [search_knowledge_base(state, "pricing")]
    if overview_request(text) and state.get("product_context"):
        return []
    if intent == "handoff":
        return None  # Discard an unsupported proposal and recover from the prospect's words.
    # Explicit selections take precedence. An overview can also refer to the
    # complete catalog without spelling out either name.
    active = state.get("product_context")
    if (not active and intent in ("overview", "question")
            and supported_overview(text, result["product_interest"])):
        identify_product_context(state, result["product_interest"])
        if intent == "overview" and not topic_request(text):
            return []
    whole_catalog = (result["product_interest"] == BOTH and intent in ("overview", "question")
                     and not product_mentions(text, active)
                     and re.search(r"\b(?:each|all|two|pair|everything|lineup|catalog|range|both)\b", text, re.I)
                     and not re.search(r"\b(?:teams?|users?|employees?|people|departments?|plans?|seats?)\b", text, re.I))
    if whole_catalog:
        identify_product_context(state, BOTH)
        if intent == "overview" and not topic_request(text) and not any(result[f] for f in FIELDS):
            return []
    if not state.get("product_context"):
        return None
    if goal_hint(text):
        state["goal_hint"] = "automation"
        return []
    if state.get("partial_goal") or UNFINISHED.search(text.strip(" .!")):
        return None  # The local assembler joins the prospect's actual fragments.
    if (intent == "thanks" and not any(result[f] for f in FIELDS) and not result["topics"]
            and not calendar_evidence(text) and not any(headcounts(text))):
        return ["You're welcome!"]

    facts = {k: source(text, result[k]) for k in FIELDS}
    if (active == BOTH and state.get("asked_field") == "use_case" and paired_goal(text)
            and not is_question(text) and meaningful(text) and not re.search(r"\d|[$€£]", text)
            and not BUDGET.search(text) and not calendar_evidence(text) and intent == "discovery"
            and not any(facts[k] for k in FIELDS if k != "use_case")):
        facts["use_case"] = text.strip(" .!")
    company, users = headcounts(text)
    if not users and re.fullmatch(r"[1-9]\d{0,8}", result["intended_users"]):
        users = source(text, result["intended_users"])
    size = SIZE.search(text)
    if size and not SIZE.search(text, size.end()):
        facts["company_size"] = size.group()
    if not result["size_group"] and not normalize_company_size(facts["company_size"] or ""):
        facts["company_size"] = None
    # A short number can correct a previously stated headcount even mid-discovery.
    prior = state.get("lead_profile", {})
    if ("company_size" in prior and "use_case" not in prior
            and normalize_company_size(text.strip(" .!"))):
        facts["company_size"] = text.strip(" .!")
    if company or users:
        facts["company_size"] = company
    # Keep facts volunteered before a question, but never turn the question
    # itself (e.g. "implementation of the solution") into a business goal.
    goal = facts["use_case"]
    if goal and (intent not in ("discovery", "question") or SELECTION.fullmatch(text)
                 or any(is_question(part) and goal in part for part in re.split(r"(?<=[.!?])\s+", text))):
        facts["use_case"] = None

    group = result["timeline_group"] if intent != "unclear" else ""
    budget = BUDGET.search(text)
    if budget and not is_question(text):
        facts["budget_signal"] = budget.group()
    chosen = [field for key, (field, _) in GROUPS.items() if result[key]]
    if (len(chosen) == 1 and intent == "discovery" and not users and not company and not is_question(text)
            and meaningful(text) and len(text.split()) <= 12):
        # A normalized model value may not occur literally ("fifty" -> "50").
        # Bind a single-field classification to the original short answer.
        field = chosen[0]
        if not (field == "budget_signal" and budget) and not any(facts[k] for k in FIELDS if k != field):
            facts[field] = text.strip(" .!")
    timing_text = facts["timeline"]
    if timing_text and (not group and not normalize_timeline(timing_text)
                        or timing_text in (facts["company_size"], facts["use_case"])
                        or timing_text.casefold() in (facts["budget_signal"] or "").casefold()):
        facts["timeline"] = None
    explicit = calendar_evidence(text)
    if explicit and (state.get("asked_field") == "timeline" or not is_question(text)):
        facts["timeline"] = explicit
        facts["use_case"] = None
    updates = {k: v for k, v in facts.items() if v}
    if users:
        updates["intended_users"] = users
    for key, (field, _) in GROUPS.items():
        if field in updates and result[key] and intent != "unclear":
            updates[key] = result[key]
    explicit_topics = topic_request(text)
    topics = explicit_topics or list(result["topics"])
    if "implementation" in topics or re.search(r"\bimplementation\b", text, re.I):
        topics.extend(["deployment", "onboarding"])
    answers = []
    if topics and (explicit_topics or intent == "question" or is_question(text)):
        answers.append(search_knowledge_base(state, " ".join(topics)))
    if updates:
        update_lead_profile(state, **updates)
    # An "overview" label alone must not swallow a reply to discovery.
    # Fall back to the grounded statement parser whenever it supplies no facts.
    if not answers and not updates and (whole_catalog or SELECTION.fullmatch(text)):
        return []
    return answers if updates or answers else None
