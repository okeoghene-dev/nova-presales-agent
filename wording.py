"""Accept short model-written questions and acknowledgments, never model-written business facts."""

import re

# Closed vocabulary for non-factual discovery questions. Each field has its own
# subject, so a valid question about a stale or unrelated field cannot slip in.
COMMON = set("""a an the you you'd your you're we we're would could can do are is does have has
how what what's when when's which where any there for in at on of to with from by about
and or that this it out so far like looking hoping thinking mind share tell me us help
could please more roughly around approximately just curious bit little idea sense get
better understand give ballpark now yet already currently right ideal ideally specific
as well all start first next if prefer rather see seeing take look considering""".split())
FIELDS = {
    "company_size": ("many big large size people employees staff work working works total across entire "
                     "whole company companywide business organization organisation team teams members "
                     "headcount overall count including everyone estimate number folks"),
    "timeline": ("timing timeline timeframe time frame date month quarter soon starting started begin "
                 "beginning roll rolling launch rollout go live implement implementation up running "
                 "aiming target targeting hoping project planned thinking planning ready exploring deploying deploy deployment"),
    "budget_signal": ("budget funding funds amount range spending spend allocated set aside planned "
                      "approved cost costs pricing prices price options comparing exploring available "
                      "working ballpark prefer helpful before deciding project team software rollout"),
    "use_case": ("want trying achieve accomplish hoping goals goal learn data measure track improve "
                 "automate simplify workflow workflows process tasks challenge challenges problem solve "
                 "focus tools connect understand explore useful most main hoping change help"),
}
WORDS = {field: COMMON | set(words.split()) for field, words in FIELDS.items()}
SUBJECT = {
    "company_size": r"\b(?:company|companywide|organization|organisation|business|headcount|employees|staff)\b",
    "timeline": r"\b(?:start|starting|started|begin|timing|timeline|timeframe|time frame|rollout|roll out|launch|go live|implementation|implement|deploy|deployment)\b",
    "budget_signal": r"\b(?:budget|funding|funds|spending|spend)\b",
    "use_case": r"\b(?:achieve|accomplish|goal|goals|measure|learn|automate|simplify|improve|solve|track|connect|challenge|focus)\b",
}
ACK = re.compile(
    r"(?:(?:thanks|thank you)(?: for (?:sharing|explaining|clarifying)(?: that| this| the context)?)?"
    r"|(?:that|it) (?:makes sense|helps(?: a lot)?)|i (?:see|understand)|got it|of course|sure"
    r"|happy to help|absolutely|fair enough|no problem|no worries|that sounds frustrating"
    r"|i can see why (?:that|this) (?:matters|would be frustrating))", re.I)
# Reflections reuse a contiguous goal fragment or a checked business concept.
# Never expand the vocabulary using arbitrary words from the prospect.
GOAL_WORDS = set("""to how many your our the a and of from in into between across more better properly
want looking see track measure compare understand improve simplify automate connect sync route
analyze analyse monitor reduce manage save learn turn convert leads lead sales sale conversions
conversion rates rate customers customer trends market insights data dashboards reporting reports
process processes tools systems workflow workflows manual work tasks tickets time teams team
performance pipeline handoffs repetitive orders follow ups""".split())


def _opening(phrase, goal):
    if ACK.fullmatch(phrase):
        return True
    match = re.fullmatch(r"(?:it sounds like |so,? )?you(?: want to|'re (?:trying|looking) to|"
                         r"'d like to) (.+)", phrase, re.I)
    if not match or not goal or re.search(r"\b(?:not|no|never|don't|without|instead of)\b", goal, re.I):
        return False
    excerpt = match[1].lower()
    if len(excerpt.split()) < 2 or not set(excerpt.split()) <= GOAL_WORDS:
        return False
    if re.search(r"\b" + re.escape(excerpt) + r"\b", goal.lower()):
        return True
    if re.fullmatch(r"(?:track|measure|understand|see) (?:(?:your )?conversions?|"
                    r"(?:the )?conversion of leads into sales)", excerpt):
        return bool(re.search(r"\bconversions?\b|\bleads?\b.{0,45}\b(?:turn into|convert to|become) sales\b",
                              goal, re.I))
    return False


def checked_reflection(candidate, goal):
    """Keep a grounded goal summary even when Llama omitted the next question."""
    if not isinstance(candidate, str) or not 1 <= len(candidate) <= 120:
        return None
    line = candidate.replace("’", "'").strip(" ")
    if (re.fullmatch(r"[A-Za-z][A-Za-z ',]+\.", line) and not ACK.fullmatch(line[:-1])
            and _opening(line[:-1], goal)):
        return line
    return None


def checked_line(candidate, field=None, goal=None):
    """Return one safe line, or None to keep the deterministic response."""
    if not isinstance(candidate, str) or not 1 <= len(candidate) <= 150:
        return None
    line = candidate.replace("’", "'").strip(" ")
    if len(line.split()) > 26 or not re.fullmatch(r"[A-Za-z][A-Za-z ',.!?]*", line):
        return None
    if field is None:
        return line if line.endswith((".", "!")) and ACK.fullmatch(line[:-1]) else None
    if field not in WORDS or not line.endswith("?"):
        return None
    parts = re.split(r"[.!] +", line)
    if len(parts) > 2:
        return None
    question = parts[-1][:-1].lower()
    if not re.fullmatch(r"[a-z']+(?:,? [a-z']+)*", question):
        return None
    words = question.replace(",", "").split()
    if len(words) < 4 or not set(words) <= WORDS[field]:
        return None
    if not re.match(r"^(?:(?:roughly|approximately|ideally|so|just curious),? )?"
                    r"(?:what|when|where|how|which|can|could|would|do|does|is|are|has|have)\b", question):
        return None
    if not re.search(SUBJECT[field], question):
        return None
    if field == "company_size" and not re.search(r"\b(?:many|large|big|size|headcount|number|count)\b", question):
        return None
    if len(parts) == 2 and not _opening(parts[0], goal):
        return parts[-1]
    return line
