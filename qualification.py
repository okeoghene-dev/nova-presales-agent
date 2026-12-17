"""Pure policy and session transitions. The model cannot invoke review or confirm."""

import re
from datetime import date

from config import SCOPES
from timing import calendar_window

FIELDS = ("use_case", "company_size", "timeline", "budget_signal")
MIN_USER_MESSAGES = 3
SIZES = ("1-10", "11-50", "51-200", "201-1000", "1000+")
TIMELINES = ("immediate", "next_month", "this_quarter", "this_year", "exploring")
EMPTY = {"", "unknown", "none", "n/a", "null", "unsure", "tbd", "not sure", "?"}
DERIVED = ("pending_review", "confirmed_profile", "profile_confirmed_by_user",
           "lead_score", "lead_tier", "assigned_pe", "booking_offered",
           "preferred_demo_datetime")

# The same evidence drives discovery and scoring. Keep timing qualifiers with
# the budget phrase so "now" does not become an implementation deadline.
NO_FUNDING = (
    r"\b(?:(?:(?:we|i) (?:currently )?(?:don't|don’t|do not) (?:yet )?have (?:a |any )?"
    r"|(?:we have |there is |there's )?no (?:available |approved )?)(?:budget|funds|funding)"
    r"(?! (?:limit|cap|constraints?|restrictions?)\b)"
    r"|(?:we |i )?(?:haven't|haven’t|have not) (?:set|approved|allocated|decided on) (?:a )?budget"
    r"|(?:we |i )?(?:haven't|haven’t|have not) (?:put|set) (?:any )?(?:money|funds) aside"
    r"|(?:budget|funding) (?:is )?not (?:yet )?approved|unfunded|zero budget)"
    r"(?: (?:has been |is )?(?:set|allocated|approved|decided))?"
    r"(?: (?:yet|for now|right now|now|at the moment|currently|this month))?\b"
)


MONEY = r"[$€£]\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kmb]))?(?!\w|\.\d|,\d)"


def lacks_funding(signal):
    return bool(re.search(NO_FUNDING, signal, re.I)
                or re.fullmatch(r"not (?:yet )?approved|[$€£]?\s*0+(?:\.0+)?(?:\s*(?:thousand|million|billion|[kmb]))?", signal, re.I))


def meaningful(value):
    return (isinstance(value, str) and 0 < len(value) <= 240 and value.isprintable()
            and value.strip().casefold() not in EMPTY
            and any(c.isalnum() for c in value)
            and not re.search(r"(?i)://|www\.|[\w-]+\.[a-z]{2,}\b", value))


def normalize_company_size(raw_text: str) -> str | None:
    text = raw_text.strip().lower()
    if text in SIZES:
        return text
    match = re.fullmatch(
        r"(?:(?:about|around|roughly|approximately|we have|we are)\s+)?"
        r"([1-9]\d{0,8}|[1-9]\d{0,2}(?:,\d{3}){1,2})"
        r"(?:\s+(?:people|staff|employees|users|seats|team members))?", text)
    if not match:
        return None
    count = int(match[1].replace(",", ""))
    return next((bucket for bucket, top in zip(SIZES, (10, 50, 200, 1000))
                 if count <= top), SIZES[-1])


def normalize_timeline(raw_text: str, today: date | None = None) -> str | None:
    text = raw_text.strip().lower().replace("_", " ")
    window = calendar_window(text, today)
    if window is not None:
        return window.group
    if re.search(r"\b(exploring|just looking|researching|not sure yet|no rush|no specific timeline)\b", text):
        return "exploring"
    if re.search(r"\b(no|not|never|unknown|unsure)\b", text):
        return None
    if re.search(r"\bnext month\b", text):
        return "next_month"
    if re.search(r"\b(immediate(?:ly)?|asap|as soon as possible|right away|this week|this month|now)\b", text):
        return "immediate"
    if "this quarter" in text:
        return "this_quarter"
    if "this year" in text or "next year" in text:
        return "this_year"
    return None


def invalidate(state):
    for key in DERIVED:
        state.pop(key, None)


def count_pair(state):
    return (state.get("raw_details", {}).get("company_size"), state.get("intended_users"))


def count_conflict(state):
    """Return company limit and users if a larger deployment needs an explanation."""
    raw, users = count_pair(state)
    if not raw or not users or state.get("external_users_for") == (raw, users):
        return None
    digits = re.search(r"\d[\d,]*", raw)
    if digits and raw not in SIZES and normalize_company_size(raw):
        limit = int(digits.group().replace(",", ""))
    else:
        group = state.get("lead_profile", {}).get("company_size")
        limit = int(group.split("-")[1]) if group in SIZES and "-" in group else None
    return (limit, users) if limit and users > limit else None


def missing_fields(state):
    profile = state.get("lead_profile", {})
    missing = [k for k in FIELDS if not meaningful(profile.get(k))]
    if count_conflict(state):
        missing.insert(0, "user_scope")
    for key, buckets in (("company_size", SIZES), ("timeline", TIMELINES)):
        if key not in missing and profile[key] not in buckets:
            missing.append(key)
    return missing


def snapshot(state):
    profile = state.get("lead_profile", {})
    raw = state.get("raw_details", {})
    return (state.get("product_context"), tuple((profile.get(k), raw.get(k)) for k in FIELDS),
            state.get("timeline_label"), state.get("intended_users"), state.get("external_users_for"),
            tuple(state.get("needs", ())))


def ready_for_review(state):
    return (state.get("product_context") in SCOPES and not state.get("partial_goal")
            and not missing_fields(state))


def confirm(state):
    pending = state.pop("pending_review", None)
    if (not ready_for_review(state) or state.get("user_turns", 0) < MIN_USER_MESSAGES
            or pending != snapshot(state)):
        return False
    state["profile_confirmed_by_user"] = True
    state["confirmed_profile"] = pending
    return True


def confirmed(state):
    return (ready_for_review(state) and state.get("user_turns", 0) >= MIN_USER_MESSAGES
            and state.get("profile_confirmed_by_user") is True
            and state.get("confirmed_profile") == snapshot(state))


def calculate_score(profile):
    size = min(2, SIZES.index(profile["company_size"]))
    speed = {"immediate": 2, "next_month": 1, "this_quarter": 1}.get(profile["timeline"], 0)
    # A disclosed absence of funding completes discovery but earns no budget point.
    score = size + speed + 1 + int(not lacks_funding(profile["budget_signal"]))
    return score, "hot" if score >= 4 else "warm" if score >= 2 else "cold"


def qualified(state):
    if not confirmed(state):
        return False
    score, tier = calculate_score(state["lead_profile"])
    return (tier in ("warm", "hot") and state.get("lead_score") == score
            and state.get("lead_tier") == tier)
