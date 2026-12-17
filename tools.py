"""Seven model-callable tools. State belongs to the application, never to tool arguments."""

import re
from config import CALENDLY_LINK, PRESALES_ENGINEERS, PRODUCTS, SCOPES, product_names
from timing import calendar_window
from qualification import (FIELDS, MONEY, SIZES, TIMELINES, calculate_score, confirmed, count_conflict, count_pair, invalidate, meaningful,
                           normalize_company_size, normalize_timeline, qualified)


PRODUCT_CLARIFICATION = ("Sorry, I didn't quite catch that. Which product would you like to explore, "
                         "Workflow Engine, Analytics or both?")


def identify_product_context(session_state: dict, product_key: str) -> str:
    if product_key not in SCOPES:
        return PRODUCT_CLARIFICATION
    if session_state.get("product_context") != product_key:
        invalidate(session_state)
        session_state.pop("partial_goal", None)
        session_state.pop("goal_hint", None)
        session_state.pop("clarification", None)
        session_state.pop("asked_field", None)
        session_state.pop("discussion_product", None)
        session_state.pop("primary_product", None)
        session_state.pop("goal_proposal", None)
        session_state["product_context"] = product_key
    return product_names(product_key)


def search_knowledge_base(session_state: dict, query: str) -> str:
    keys = SCOPES.get(session_state.get("product_context"), ())
    if not keys:
        return PRODUCT_CLARIFICATION
    focus = session_state.get("question_product") or session_state.get("discussion_product")
    if focus in keys:
        keys = (focus,)
    answers = []
    for key in keys:
        product = PRODUCTS[key]
        facts = [v for topic, v in product["knowledge_base"].items()
                 if re.search(rf"\b{topic}\b", query, re.I)]
        label = product["display_name"] + "\n" if len(keys) > 1 else ""
        if facts:
            answers.append(label + "\n".join(facts))
    return "\n\n".join(answers) or "I couldn't find that topic in the product notes."


def update_lead_profile(session_state: dict, company_size: str = None, use_case: str = None,
                        timeline: str = None, budget_signal: str = None, timeline_group: str = None,
                        size_group: str = None, budget_group: str = None, intended_users: str = None) -> str:
    if timeline_group is not None and (timeline_group not in TIMELINES or not meaningful(timeline)):
        return "A timeline category needs a valid group and the prospect's wording."
    if size_group is not None and (size_group not in SIZES or not meaningful(company_size)):
        return "A size category needs a valid group and the prospect's wording."
    if budget_group is not None and (budget_group not in ("unfunded", "provided")
                                     or not meaningful(budget_signal)):
        return "A funding category needs a valid group and the prospect's wording."
    profile = session_state.setdefault("lead_profile", {})
    raw = session_state.setdefault("raw_details", {})
    old_counts = count_pair(session_state)
    if isinstance(intended_users, str) and re.fullmatch(r"[1-9]\d{0,8}", intended_users.replace(",", "")):
        count = int(intended_users.replace(",", ""))
        if count != session_state.get("intended_users"):
            invalidate(session_state)
            session_state["intended_users"] = count
    changes = {"company_size": company_size, "use_case": use_case,
               "timeline": timeline, "budget_signal": budget_signal}
    normalize = {"company_size": normalize_company_size, "timeline": normalize_timeline}
    for key, value in changes.items():
        if value is None:
            continue
        text = value.strip() if meaningful(value) else ""
        normalized = normalize.get(key, str)(text) if text else None
        if key == "use_case" and profile.get(key) != normalized:
            session_state.pop("needs", None)
        if key == "company_size" and size_group and not normalized and not re.search(r"\d", text):
            normalized = size_group
        if key == "budget_signal" and budget_group == "unfunded" and not re.search(MONEY, text, re.I):
            normalized = "unfunded"
        if key == "timeline":
            window = calendar_window(text)
            session_state.pop("timing_choices", None)
            session_state.pop("timeline_issue", None)
            old_label = session_state.pop("timeline_label", None)
            if window and window.label:
                session_state["timeline_label"] = window.label
            if old_label != session_state.get("timeline_label"):
                invalidate(session_state)
            if window and window.issue:
                session_state["timeline_issue"] = window.issue
                if window.choices:
                    session_state["timing_choices"] = window.choices
            # A stale or conflicting date cannot be rescued by a model category.
            if (not window and timeline_group and not normalized and text
                    and not re.search(r"\b(?:not|never|no longer|unknown|unsure|don't|can't)\b", text, re.I)):
                normalized = timeline_group
            if normalized:
                session_state.pop("clarification", None)
        if not normalized:
            # An ambiguous correction must never leave the old value eligible.
            invalidate(session_state)
            profile.pop(key, None)
            raw.pop(key, None)
        elif profile.get(key) != normalized or raw.get(key) != text:
            invalidate(session_state)
            profile[key], raw[key] = normalized, text
    if old_counts != count_pair(session_state):
        session_state.pop("external_users_for", None)
    if count_conflict(session_state):
        return "Please clarify the employee and intended user counts before qualification."
    missing = [k for k in FIELDS if k not in profile]
    return "Still needed: " + ", ".join(missing) if missing else "Details captured for review."


def score_lead(session_state: dict) -> str:
    if not confirmed(session_state):
        return "Scoring requires completed discovery and confirmation of the current review."
    score, tier = calculate_score(session_state["lead_profile"])
    session_state.update(lead_score=score, lead_tier=tier)
    return f"Qualification score {score}/6 ({tier})."


def _candidate(state):
    if not qualified(state):
        return None
    required = SCOPES[state["product_context"]]
    return next((pe["name"] for pe in PRESALES_ENGINEERS if pe["available"]
                 and all(key in pe["products"] for key in required)), None)


def offer_demo_booking(session_state: dict, reason: str, preferred_datetime: str = None) -> str:
    # No time selection or booking API. Model-supplied dates are deliberately ignored.
    session_state.pop("booking_offered", None)
    candidate = _candidate(session_state)
    if not candidate or session_state.get("assigned_pe") != candidate:
        return "Booking requires current qualification and a matching engineer."
    if session_state.get("interview") or session_state.get("live_demo") or session_state.get("voice_trial"):
        return "Eligible for a demo. Booking links are disabled in this walkthrough."
    if not re.fullmatch(r"https://calendly\.com/[A-Za-z0-9_-]+/[A-Za-z0-9_-]+/?", CALENDLY_LINK):
        return "No valid booking link is configured. No meeting has been scheduled."
    session_state["booking_offered"] = True
    return f"Choose a demo time on the shared booking page: {CALENDLY_LINK}"


def assign_presales_engineer(session_state: dict) -> str:
    candidate = _candidate(session_state)
    session_state.pop("booking_offered", None)
    session_state.pop("assigned_pe", None)
    if not candidate:
        if not qualified(session_state):
            return "Assignment requires a confirmed, scored warm or hot profile."
        return "No available engineer covers your full selection in the local roster."
    session_state["assigned_pe"] = candidate
    return f"Local engineer match: {candidate}. " + offer_demo_booking(session_state, "qualified")


ESCALATION = ("I flagged this request in this session only. No human has been notified. "
              "Please contact the sales team directly for follow-up.")


def requests_person(text):
    """Only prospect wording can authorize the local flag, never a model-generated reason."""
    text = text.lower().replace("’", "'").replace("´", "'").strip()
    if re.search(r"\b(?:no|not|never|without|don't|can't|avoid|instead of|before|rather than)\b", text):
        return False
    person = (r"(?:(?:a|an|the|your) )?(?:(?:real|live|human|sales|presales|support) )?"
              r"(?:human|person|someone|agent|representative|rep|specialist|engineer|sales team|support team)")
    request = (r"(?:(?:can|could|would|may) (?:you|i|we) |(?:i|we) (?:want|need|would like) to |"
               r"(?:i|we)'d like to |let me )?(?:please )?")
    return bool(re.fullmatch(rf"(?:please )?{person}(?: please)?[.!?]*", text)
                or re.match(rf"{request}(?:talk (?:to|with)|speak (?:to|with)|connect me (?:to|with)|"
                            rf"put me through to|transfer me to|contact|get me)\s+(?:{person}|sales)"
                            r"(?=$|[,.!?]|\s+(?:please|about|now|for|to|regarding|instead)\b)", text)
                or re.fullmatch(rf"(?:i|we) (?:need|want|would like) {person}(?: please)?[.!?]*", text)
                or re.search(rf"\b{person} (?:call|contact|email|reach out to) me\b", text)
                or re.fullmatch(r"(?:please )?escalate (?:this|my request)(?: please)?[.!?]*", text))


def escalate_to_human(session_state: dict, reason: str, *, user_text=None) -> str:
    if not user_text or not requests_person(user_text):
        return "A local follow-up flag requires an explicit request to speak to someone."
    session_state.update(escalated=True, escalation_reason="Prospect requested human contact")
    return ESCALATION


def _schema(fn, description, fields=None, required=()):
    properties = {name: {"type": "string", "description": help_text}
                  for name, help_text in (fields or {}).items()}
    if "product_key" in properties:
        properties["product_key"]["enum"] = list(SCOPES)
    return {"type": "function", "function": {
        "name": fn.__name__, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False}}}


TOOL_SCHEMAS = [
    _schema(identify_product_context, "Select the requested product or both.",
            {"product_key": "Catalog key"}, ["product_key"]),
    _schema(search_knowledge_base, "Look up product facts.",
            {"query": "pricing, integrations, deployment, onboarding or limits"}, ["query"]),
    _schema(update_lead_profile, "Extract only exact quotes from the latest user message.",
            {"company_size": "Company-wide headcount", "intended_users": "Number of intended users only",
             "use_case": "Business goal",
             "timeline": "Prospect's timing phrase", "timeline_group": "One of " + ", ".join(TIMELINES),
             "budget_signal": "Budget or funding status"}),
    _schema(score_lead, "Check score after the application confirms discovery."),
    _schema(assign_presales_engineer, "Match a confirmed warm or hot lead with an engineer."),
    _schema(offer_demo_booking, "Repeat the shared link only after a valid match.",
            {"reason": "Reason for repeating link"}, ["reason"]),
    _schema(escalate_to_human, "Flag a request locally. No human is notified.",
            {"reason": "Reason for flag"}, ["reason"]),
]
AVAILABLE_TOOLS = {fn.__name__: fn for fn in (
    identify_product_context, search_knowledge_base, update_lead_profile,
    score_lead, assign_presales_engineer, offer_demo_booking, escalate_to_human)}
PARAMETERS = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}
