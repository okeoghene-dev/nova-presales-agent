"""Recognize clear conversational answers locally. Defer ambiguous requests to Ollama."""

import re
from difflib import get_close_matches

from config import BOTH, PRODUCTS, SCOPES
from qualification import MONEY, NO_FUNDING, meaningful, missing_fields, normalize_company_size
from timing import OFFSET, PERIOD, calendar_window
from tools import (PRODUCT_CLARIFICATION, escalate_to_human, requests_person,
                   search_knowledge_base, update_lead_profile)

INTEREST = (r"(?:(?:i(?:['’´]m| am)|we(?:['’´]re| are))\s+)?"
            r"(?:interested in|looking (?:at|into)|considering|let's (?:try|discuss)|"
            r"(?:i|we)(?:['’]d like| would like| want)(?: to (?:try|explore|(?:know|learn|hear)(?: more)? about))?|"
            r"switch to|(?:can you )?(?:tell me|talk to me)(?: more)? about|what is|what's)")
PRODUCT_NAME = r"(?:loomstack )?(?:analytics|workflow(?: engine)?)\b"
PAIR = (rf"(?:(?:both )?{PRODUCT_NAME}\s*(?:and|&|\+|versus|vs\.?)\s*{PRODUCT_NAME}"
        r"|(?:both|the two)(?: of them| of your products| products| solutions| options)?\b"
        r"(?=$|[.,;:!?]|\s+(?:actually|please|for|to|and|together|first)\b))")
SELECTION = re.compile(
    rf"^(?:(?:{INTEREST}|compare|show me|only|just|(?:let's )?focus on)\s+)?(?:the |your )?(?:{PAIR}|{PRODUCT_NAME})"
    r"(?: (?:products?|solutions?|tools?|platform|option|one))?(?: actually| together)?(?: please)?"
    r"(?:[.,;:!? -]+(?:and |for |to )?)?", re.I)
QUESTION = re.compile(r"^(?:what|how|which|when|who|why|where|can|could|does|do|is|are|"
                      r"tell me|show me|explain)\b", re.I)
DISCUSSION = re.compile(
    rf"^(?:(?:ok(?:ay)?|sure|now)[, ]+)?(?:let['’´]?s|let us|can we|could we|i(?:'d| would) like to) "
    rf"(?:talk about|discuss|start with|look at|explore) (?:the )?{PRODUCT_NAME}"
    r"(?: (?:tool|product|solution))?(?: first)?[\s,.!?-]*", re.I)
PRICE_ONLY = re.compile(
    r"^(?:please )?(?:(?:i|we)(?:['’´]d| would)? (?:like|want|need|prefer) (?:to )?"
    r"|(?:can|could|may) (?:i|we|you) |let (?:me|us) )?(?:(?:see|check|review|get|know|understand|"
    r"look at|hear about|show(?: me| us)?|share|tell me about) )?(?:the |your |some )?"
    rf"(?:{PRODUCT_NAME} )?"
    r"(?:pric(?:e|es|ing)|costs?|rates?)(?: (?:details|options|plans))?(?: first)?(?: please)?[.!? ]*$", re.I)
TOPICS = {
    "pricing": r"pric(?:e|es|ing)|costs?|how much",
    "integrations": r"integrat(?:e|es|ions?)|connectors?|connect (?:to|with)|works? with",
    "deployment": r"deploy(?:ment)?|host(?:ed|ing)?|own servers?|on[- ]premises?|cloud[- ]only|implementation",
    "onboarding": r"onboarding|set[- ]?up(?: time)?|implementation",
    "limits": r"limits?|limitations|rate limit|refresh(?: rate)?|real[- ]time",
}
SIZE = re.compile(r"\b(?:(?:about|around|roughly|approximately) )?(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d*)\s+"
                  r"(?:people|staff|employees|team members)\b", re.I)
COUNT = r"([1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,8})"
USERS = re.compile(rf"\b{COUNT}\s+(?:(?:sales|support|marketing|finance|operations)\s*"
                   r"(?:people|staff|reps|employees|team members|users|seats)|(?:intended |active )?(?:users|seats|licenses)"
                   r"|(?:people |employees |of (?:us|them) )?(?:who |that )?(?:will |would )?"
                   r"(?:(?:be )?us(?:e|ing)|be (?:in|on) (?:the |this )?(?:solution|platform|tool)|"
                   r"need (?:access|(?:the |this |your )?(?:solution|software|tool|product|platform|licenses?|seats?))))\b", re.I)
TOTAL = re.compile(rf"\b(?:(?:team|company|workforce|staff|headcount) of\s+|company size is\s+)?{COUNT}"
                   r"(?:\s+(?:people|staff|employees|team members))?\s+"
                   r"(?:across (?:the |our )?(?:entire |whole )?company|company[- ]?wide|in total|in (?:the |our )?company|overall|total)\b", re.I)
WHEN = re.compile(r"\b(?:this (?:week|month|quarter|year)|next (?:month|quarter|year)|"
                  r"immediate(?:ly)?|asap|as soon as possible|right away|[1-9]\d{0,2} months?|q[1-4](?: 20\d\d)?|"
                  r"(?:(?:just|still) )?exploring|no rush|just looking|researching|no specific timeline)\b", re.I)
BUDGET = re.compile(rf"(?:{NO_FUNDING}|\b(?:"
                    r"(?:budget|funding)(?: is| has been)? (?:not (?:yet )?)?approved|"
                    rf"approved (?:budget|funding)|zero budget)\b|{MONEY})", re.I)
COMPARING = re.compile(r"\b(?:review(?:ing)?|compar(?:e|ing)|weigh(?:ing)?|look(?:ing)? at)"
                       r" (?:our |my |the )?(?:options|plans|prices|alternatives)\b", re.I)
GOAL = re.compile(r"^(?:(?:we|i)(?: are|'re| am|'m)? (?:looking|want|need|plan|hope|trying)"
                  r"(?: to| for)?|(?:we|i)(?: would|['’]d) like to|(?:our |my )?(?:use case|goal) (?:is )?)\b", re.I)
UNFINISHED = re.compile(r"\b(?:to|for|and|our|my|the|with|of|a|an|we have|we are|looking|"
                        r"analyse|analyze|automate|connect|track|improve|integrate)$", re.I)
FILLER = re.compile(r"(?:(?:we have|i have|we are|we're|there are|about|around|actually|for|in|"
                    r"within|and|with|(?:a |our )?budget(?: is| of)?|yes but|our project is|starting|by|"
                    r"(?:we )?(?:want|plan) to start|start|we need it|we can start)\b|[\s,;:.!-])*", re.I)


CORRECTION = re.compile(
    r"^(?:actually[,\s]+|correction[,\s]+|sorry[,\s]+)?"
    r"(?:(?:we['’]re|we are|we have|there are|we now have|it['’]s|make that)\s+)?"
    rf"(?:(?:only|just|about|roughly|now)\s+)*{COUNT}\s+"
    r"(?:employees|people|staff|team members)(?: now| in total| company-wide)?[.! ]*$", re.I)


_ONES = "one two three four five six seven eight nine".split()
_SMALL = _ONES + "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUES = {word:i for i, word in enumerate(_SMALL, 1)}
_VALUES.update({word:10*i for i, word in enumerate(_TENS, 2)})
_UNIT = "(?:" + "|".join(_ONES) + ")"
_SUB100 = rf"(?:(?:{'|'.join(_TENS)})(?:[ -]{_UNIT})?|{'|'.join(_SMALL)})"
_SPOKEN_COUNT = re.compile(
    rf"\b(?:(?:a|{_UNIT}) hundred(?: (?:and )?{_SUB100})?|{_SUB100})"
    r"(?= (?:sales |support |marketing |finance |operations )?(?:people|employees|users|staff|seats|reps|team members)\b)", re.I)


def _numeric_count(match):
    words = match.group().casefold().replace("-", " ").split()
    value = 0
    for word in words:
        if word == "hundred":
            value *= 100
        elif word != "and":
            value += 1 if word == "a" else _VALUES[word]
    return str(value)


def paired_counts(text):
    """Only match a complete pair. Leave mixed timing, funding or pricing replies to discovery."""
    pair = re.fullmatch(
        rf"(?:(?:we have|there are|we are) )?(?:(?:a |our )?(?:total )?(?:staff strength|headcount|workforce|staff count) (?:of |is ))?"
        rf"(?:about |roughly )?{COUNT}(?: (?:staff members|staff|employees|people|in total))?[, ]+"
        rf"(?:however|but|and)[, ]+(?:(?:these tools|this solution|it|the product|the system) (?:will|would) be used by )?"
        rf"(?:only |just )?{COUNT} (?:people|staff members|staff|employees|users|seats|sales reps)"
        r"(?: (?:will|would) (?:use|be using) (?:it|the solution|this solution|the product|these tools))?"
        r"(?: (?:within|on|in) (?:our|the) sales team)?[.! ]*", text, re.I)
    if pair and re.search(r"\b(?:use|using|used|users|seats)\b", text, re.I):
        return pair.groups()
    return None


def headcounts(text):
    """Return company evidence and user count separately. A department isn't the company."""
    if pair := paired_counts(text):
        return pair
    original = text
    if not re.search(r"\b(?:thousand|million|or|minus|not|between)\b", text, re.I):
        text = _SPOKEN_COUNT.sub(_numeric_count, text)
    if text != original and re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|hundred)\s+\d",text,re.I):
        return None, None
    users = USERS.search(text)
    correction = CORRECTION.fullmatch(text)
    if correction and (not SIZE.fullmatch(text.strip(" .!")) and
                       re.search(r"\b(?:only|just|now|we['’]re|we are|make that|correction)\b", text, re.I)):
        return correction[1], None
    total = TOTAL.search(text)
    company = total[1] if total else None
    if users and not total:
        candidates = [m.group() for m in SIZE.finditer(text)
                      if m.end() <= users.start() or m.start() >= users.end()]
        if len(candidates) == 1:
            company = candidates[0]
    return company, users[1] if users else None


def calendar_evidence(text):
    """Preserve qualifiers like 'start of' and explicit years even if the model drops them."""
    clean = text.strip(" .!?")
    if not calendar_window(clean) or BUDGET.search(clean) or topic_request(text):
        return None
    if len(clean.split()) <= 12 and not SIZE.search(text) and not re.search(
            r"\b(?:employees|users|seats|budget|pricing|funding|approved|automate|integrate)\b", clean, re.I):
        return clean
    return None


def is_question(text):
    return "?" in text or bool(QUESTION.match(text))


def overview_request(text):
    """Repair only a short catalog request. Never rewrite a discovery fact or confirmation."""
    text = re.sub(r"^(?:what does (.+?) do|remind me what (.+?) does)[.?! ]*$",
                  lambda m: m[1] or m[2], text.strip(), flags=re.I)
    words = re.findall(r"[a-z0-9']+", text.lower())
    if not words or len(words) > 10 or any(len(word) > 20 for word in words):
        return None
    vocabulary = ("about", "explore", "workflow", "engine", "analytics", "products", "them")
    repaired = []
    for word in words:
        matches = get_close_matches(word, vocabulary, n=1, cutoff=.83) if len(word) >= 4 else []
        repaired.append(matches[0] if matches else word)
    phrase = re.sub(r"\bboth (?:o |of )?them\b", "both", " ".join(repaired))
    phrase = re.sub(r"^tell (?:me )?(?:more )?(?:about )?", "", phrase)
    if not SELECTION.fullmatch(phrase):
        return None
    if re.search(r"\bboth\b|\bthe two\b", phrase):
        return BOTH
    keys = [key for key in PRODUCTS if key.split("_")[-1] in phrase.split()]
    return keys[0] if len(keys) == 1 else None


def supported_overview(text, proposed):
    """Validate an indirect model selection against the catalog and the current message."""
    if not proposed or not re.search(r"\b(?:one|tool|product|solution|option)\b", text, re.I):
        return False
    if re.search(r"\b(?:not|neither|don't|except|instead|without)\b", text, re.I):
        return False
    words = re.findall(r"[a-z]+", text.lower())
    # Require a catalog-specific clue. A model guess or a shared word like "sales" isn't enough.
    matches = set()
    clues = {"loomstack_analytics": ("analytics", "dashboard", "dashboards", "reporting"),
             "loomstack_workflow": ("workflow", "automation", "automate", "automates")}
    for key, anchors in clues.items():
        if any(get_close_matches(word, anchors, n=1, cutoff=.83) for word in words if len(word) >= 5):
            matches.add(key)
    return matches == {proposed}


def product_mentions(text, active=None):
    """Resolve a selection while distinguishing 'both products' from 'both teams'."""
    names = [key for key in PRODUCTS if re.search(rf"\b{key.split('_')[-1]}\b", text, re.I)]
    if not names and (overview := overview_request(text)):
        return [overview]
    if len(names) == 1 and DISCUSSION.match(text):
        return names
    if re.search(rf"\b{PAIR}", text, re.I) or re.search(r"\bboth (?:products|solutions|options)\b", text, re.I):
        return [BOTH]
    if len(names) == 2:
        return names if re.search(r"\bor\b", text, re.I) and not re.search(
            r"\b(?:compare|difference|both)\b", text, re.I) else [BOTH]
    if active == BOTH and not SELECTION.match(text) and not is_question(text) and not topic_request(text):
        if not re.search(r"\b(?:only|switch|instead|just|focus on)\b", text, re.I):
            return []
    if active and not SELECTION.match(text) and not re.search(
            r"\b(?:loomstack|workflow engine|workflow solution|switch to)\b", text, re.I):
        if re.search(r"\b(?:my|our|the|current|existing|sales) workflow\b", text, re.I):
            names = [k for k in names if k != "loomstack_workflow"]
    if active and names and names[0] != active and re.search(r"\b(?:too|also|as well|add)\b", text, re.I):
        return [BOTH]
    return names


GOAL_EVIDENCE = re.compile(
    r"\b(?:automate|connect|track|reporting|dashboards?|sync|measure|analyse|analyze|"
    r"insights|conversions?|convert(?:s|ing|ed)?|metrics?|kpis?|leads?|compare|integrate|"
    r"reports?|simplify|simplifying|streamline|route|reduce|forecast|improve|sales pipeline)\b", re.I)


def paired_goal(text):
    return bool(re.search(r"\b(?:automat\w*|simplify|streamline|route|sync)\b", text, re.I)
                and re.search(r"\b(?:measur\w*|track|analy[sz]e|conversions?|reporting)\b", text, re.I))


def redirect_scope(state):
    active = state.get("product_context")
    if active in PRODUCTS:
        return (f"I can help with {PRODUCTS[active]['display_name']}. "
                "Would you like an example, pricing or setup information?")
    return "I can help with Loomstack products. Would you like to explore Workflow Engine, Analytics or both?"


def dialogue_repair(state, text):
    """Resolve high-risk ambiguity without storing an inferred goal or using up a model turn."""
    choice = state.pop("sales_choice", False)
    if re.search(r"\b(?:weather|(?:football|baseball|soccer) (?:score|game)|"
                 r"(?:write|tell me) (?:a |an )?(?:joke|poem)|recipe for)\b", text, re.I) and not re.search(
                     r"\b(?:pipeline|revenue|customers?|sales|workflow|analytics|dashboard|crm)\b", text, re.I):
        return [redirect_scope(state)]
    if not state.get("product_context"):
        return None
    clean = text.casefold().strip(" .!,")
    if re.fullmatch(r"(?:(?:can|could) you )?(?:(?:show|give) me )?(?:an? )?example(?: please)?[?]?", clean):
        focus = state.get("discussion_product", state["product_context"])
        if focus == BOTH:
            return ["For example, Workflow Engine could route a new lead to a rep. "
                    "Analytics could show how many of those leads become customers."]
        if focus == "loomstack_workflow":
            return ["For example, a new lead in your CRM could trigger a follow-up task for the sales team."]
        return ["For example, a dashboard could compare lead conversion rates across your sales teams."]
    if choice:
        if re.fullmatch(r"(?:(?:the )?(?:first|former|1)(?: one)?|(?:i meant )?(?:sales )?conversions?(?: rates?)?)", clean):
            update_lead_profile(state, use_case="Measure sales conversion rates")
            return []
        if re.fullmatch(r"(?:(?:the )?(?:second|latter|2)(?: one)?|(?:sales )?(?:calls|conversations|recordings))", clean):
            return ["The product notes don't say that Analytics can record or transcribe calls. "
                    "What would you like to learn from those conversations?"]
        if clean in ("yes", "confirm", "correct"):
            state["sales_choice"] = True
            return ["Which did you mean, conversion rates or conversations with customers?"]
    if (re.search(r"\bsales conversations?\b", clean)
            and state.get("asked_field") == "use_case" and not is_question(text)
            and not re.search(r"\b(?:calls?|recordings?|transcripts?|conversions?)\b", clean)):
        state["sales_choice"] = True
        return ["I heard 'sales conversations'. Do you mean sales conversion rates, "
                "or the conversations your team has with customers?"]
    return None


def product_followup(state, text):
    """Keep both products selected while answering a short follow-up about one."""
    if state.get("product_context") != BOTH:
        return None
    match = re.fullmatch(r"(?:(?:how|what) about|and)(?: (?:for|foe))? (?:the )?"
                         r"(?:loomstack )?(workflow(?: engine)?|analytics)(?: product| tool)?[ ?.!,]*", text, re.I)
    if match:
        key = "loomstack_" + match[1].lower().split()[0]
    elif (re.search(r"\b(?:you only talked about|you only mentioned) (?:the )?analytics\b", text, re.I)
          and re.search(r"\b(?:auto[m]?ate|automation|workflow)\b", text, re.I)
          and not re.search(r"\d|[$€£]", text)):
        return ("You're right, let's focus on Workflow Engine. For example, when a lead changes "
                "stage in your CRM, a workflow could create a task for the next person in the pipeline.")
    else:
        return None
    if state.get("recent_topics"):
        return search_knowledge_base({**state, "question_product": key}, " ".join(state["recent_topics"]))
    goal = state.get("lead_profile", {}).get("use_case", "")
    if re.search(r"\b(?:leads?|pipeline|sales|conversions?)\b", goal, re.I):
        if key == "loomstack_workflow":
            return ("For your sales pipeline, Workflow Engine could route a new CRM lead to a rep "
                    "and trigger a follow-up task. You could then measure how many of those leads convert.")
        return "With Analytics, you could compare the percentage of leads that convert at each sales stage."
    return PRODUCTS[key]["description"]


def contextual_update(state, text):
    """Resolve cross-turn corrections and explicit disclosures before model routing."""
    if not state.get("product_context"):
        return None
    clean = text.strip(" .!")
    if state.get("asked_field") == "company_size" and not is_question(text):
        counts = re.fullmatch(
            rf"(?:(?:we have|there are) )?(?:(?:about|roughly|around) )?{COUNT} (?:heads|employees|people)"
            rf"[, ]+(?:(?:however|but|and) )?(?:only |just )(?:like |about )?{COUNT} (?:people|staff|employees)"
            r"(?: (?:making|on|for|using|needing) (?:this|the) (?:solution|tool|product))?"
            r"(?:, (?:the |our )?sales (?:people|team)(?: really)?)?", clean, re.I)
        if counts:
            total, seats = counts.groups()
            update_lead_profile(state, company_size=total)
            if re.search(r"\b(?:using|needing)\b", clean, re.I):
                update_lead_profile(state, intended_users=seats)
                return []
            state["seat_proposal"] = seats
            return [f"I heard {total} employees overall. Are the {seats} people the ones who'd use the product?"]
        if match := re.fullmatch(rf"(?:(?:we have|there are) )?(?:about |roughly )?{COUNT} heads", clean, re.I):
            update_lead_profile(state, company_size=match[1])
            return []
    correction = re.fullmatch(r"(?:yes|no|confirm|confirmed|i confirm|that looks good)[, ]+"
                              r"(?:(?:but|except|actually|change that to)[, ]+)?(.+)", clean, re.I)
    if correction:
        rest = correction[1]
        if re.fullmatch(NO_FUNDING, rest, re.I):
            update_lead_profile(state, budget_signal=rest)
            return []
        if match := CORRECTION.fullmatch(_SPOKEN_COUNT.sub(_numeric_count, rest)):
            update_lead_profile(state, company_size=match[1])
            return []
        if re.fullmatch(r"(?:(?:change|set|update) (?:(?:our|the|my) )?budget to )?" + MONEY, rest, re.I):
            clean = rest
        if revised := re.fullmatch(r"(?:(?:change|set|update) (?:the |our )?(?:timeline|start) to )?"
                                   r"((?:next|this) (?:year|month)|q[1-4](?: 20\d\d)?)(?: instead)?", rest, re.I):
            update_lead_profile(state, timeline=revised[1])
            return []
    amounts = re.findall(MONEY, clean, re.I)
    if amounts and (re.search(r"\b(?:budget|funding)\b", clean, re.I)
                    or state.get("asked_field") == "budget_signal"):
        edit = re.fullmatch(
            rf"(?:(?:please |(?:can|could|would) you (?:please )?)?(?:change|set|update|correct|make) "
            rf"(?:(?:my|our|the) )?(?:budget|funding) (?:to )?|(?:(?:my|our|the) )?"
            rf"(?:budget|funding)(?: is| of)? )?(?:about |around |roughly )?({MONEY})[?]?", clean, re.I)
        repeat = re.fullmatch(rf"({MONEY}) for (?:the |our )?budget,? not ({MONEY}),? ({MONEY})", clean, re.I)
        if repeat and repeat[1].casefold() == repeat[3].casefold():
            update_lead_profile(state, budget_signal=repeat[1])
            return []
        if edit and (not is_question(text) or re.match(r"^(?:can|could|would) you ", clean, re.I)):
            update_lead_profile(state, budget_signal=edit[1])
            return []
        if (len(amounts) > 1 or re.search(r"\b(?:not|instead of|rather than)\s*[$€£]",clean,re.I)) and not topic_request(text):
            update_lead_profile(state, budget_signal="")
            state["_budget_unclear"] = True
            state["asked_field"] = "budget_signal"
            return ["I heard different amounts. Please give one budget with its currency and scale."]
    if (re.search(r"\b(?:tell me about|show me|see|share|explain) (?:a |the |your )?(?:pricing|prices?|costs?)\b", clean, re.I)
            and (unfunded := re.search(NO_FUNDING,clean,re.I)) and not amounts
            and not SIZE.search(clean) and not WHEN.search(clean[:unfunded.start()])
            and not re.search(r"\b(?:approved|allocated|funded)\b", clean[unfunded.end():], re.I)):
        update_lead_profile(state, budget_signal=unfunded.group())
        return [search_knowledge_base(state, "pricing")]
    if re.fullmatch(r"(?:(?:yeah|yes|okay|sure)[, ]+)?(?:talk to me about|tell me about|explain|show me) "
                    r"(?:the |your )?(?:setup|set up|onboarding)(?: information| process)?(?: please)?[?]?", clean, re.I):
        return [search_knowledge_base(state, "onboarding")]
    if re.fullmatch(r"(?:alright|okay|great)[, ]+that['’]s good[, ]+(?:it|that) works", clean, re.I):
        return []
    if re.fullmatch(r"(?:(?:i think |alright[, ]+|okay[, ]+)?(?:that(?:'s| is) good|that works|sounds good)"
                    r"(?: out)?(?: (?:for us|of this))?(?: fine)?(?: actually)?(?:[, ]+it works)?[.!, ]*)?"
                    r"(?:let['’]s move on|let['’]s continue|move on|what['’]s next\??)", clean, re.I):
        return []
    if _SPOKEN_COUNT.search(clean) and not is_question(text) and not (WHEN.search(clean) or BUDGET.search(clean)):
        company, users = headcounts(clean)
        if company and users:
            update_lead_profile(state, company_size=company, intended_users=users)
            return []
        if state.get("auto") or state.get("guided") or state.get("lean") or state.get("interview") or state.get("live_demo"):
            numeric = _SPOKEN_COUNT.sub(_numeric_count, clean)
            if SIZE.fullmatch(numeric):
                update_lead_profile(state, company_size=numeric)
                return []
    if not is_question(text) and not BUDGET.search(clean):
        tentative = re.fullmatch(r"(?:i am |i'm |we're |we are )?not sure yet,? but let['’]s say "
                                 r"((?:in )?(?:one|two|three|\d{1,2}) months?(?: time)?)(?: we are looking to implement)?",
                                 clean, re.I)
        if tentative:
            update_lead_profile(state, timeline=tentative[1])
            return []
        if state.get("asked_field") == "timeline" and OFFSET.search(clean) and PERIOD.search(clean):
            update_lead_profile(state, timeline=clean)
            return []
    if state.get("asked_field") == "budget_signal" and re.fullmatch(
            r"(?:(?:ok(?:ay)?|great)[, ]+)?(?:that works|sounds good|that sounds good)(?: for (?:me|us))?", clean, re.I):
        return ["Glad that helps. Has funding been approved, or are you still working out the budget?"]
    # Separate an explicit funding statement from a question or correction in either order.
    funding = None
    for boundary in re.finditer(r"[,;.!?]\s*(?:and )?|\s+and\s+", clean, re.I):
        parts = (clean[:boundary.start()].strip(), clean[boundary.end():].strip())
        for i in (0, 1):
            if BUDGET.fullmatch(parts[i]):
                funding, clean = parts[i], parts[1-i]
                break
        if funding:
            break
    if funding and topic_request(clean) == ["pricing"] and not re.search(r"\d|[$€£]", clean):
        update_lead_profile(state, budget_signal=funding)
        if re.search(r"\bboth\b", clean, re.I) and state["product_context"] == BOTH:
            state["question_product"] = BOTH
        return [search_knowledge_base(state, "pricing")]
    previous = state.get("raw_details", {}).get("timeline", "")
    match = re.fullmatch(
        r"(?P<cue>(?:(?:no|sorry|actually|correction)[, ]+)?(?:(?:i meant|make that|i mean|it should be) )?"
        r"(?:(?:the |our )?(?:timeline|start|rollout|launch)(?: date)? (?:should be |is )?)?(?:in |by |for )?)"
        r"(?P<year>20\d{2})(?P<alternative> (?:or|to) 20\d{2})?", clean, re.I)
    if not match or (not previous and state.get("asked_field") != "timeline" and not match["cue"]):
        return None
    if not match["cue"] and not funding:
        if state.get("asked_field") == "company_size":
            return None
        if state.get("asked_field") == "budget_signal" and not match["alternative"]:
            year = match["year"]
            return [f"Is {year} the year you want to start or a budget amount? "
                    f"Say 'in {year}' for the year or include the currency for an amount."]
    periods = list(PERIOD.finditer(previous))
    if len(periods) == 1 and periods[0]["period"].lower() != "next quarter" and not match["alternative"]:
        period = periods[0]
        stem = previous[period.start():period.end("period")]
        update_lead_profile(state, timeline=stem + " " + match["year"], budget_signal=funding)
    else:
        update_lead_profile(state, timeline="", budget_signal=funding)
        state["timeline_issue"] = "Could you specify a month or quarter and year?"
    return []


def goal_hint(text):
    """Broad interest merits a concrete example rather than a qualification point."""
    return bool(re.fullmatch(r"(?:(?:i|we)(?: am| are|['’]m|['’]re)? (?:interested in|looking at) )?"
                             r"(?:general )?automation(?: generally| in general)?[.! ]*", text, re.I))


def acknowledgement(text):
    return bool(re.fullmatch(r"(?:(?:ok(?:ay)?|great|cool|perfect)[,!. ]+)?"
                             r"(?:thanks|thank you)(?: very much| so much)?[.! ]*", text, re.I))


def _extract_details(text, expected):
    """Keep the original spans. Never treat a price or a date as a headcount."""
    details = {}
    spans = []
    for field, pattern in (("budget_signal", BUDGET), ("company_size", SIZE),
                           ("timeline", PERIOD), ("timeline", OFFSET), ("timeline", WHEN)):
        matches = [m for m in pattern.finditer(text)
                   if not any(start < m.end() and m.start() < end for start, end in spans)]
        if not matches:
            continue
        if field in details or len(matches) > 1 or re.search(r"\b(?:not|never|no longer|or|minus)\s*$|-$",
                                         text[:matches[0].start()], re.I):
            return {}, text
        match = matches[0]
        details[field] = match.group().rstrip(".,")
        spans.append(match.span())
    if not details and expected == "company_size" and normalize_company_size(text):
        return {"company_size": text}, ""
    if (list(details) == ["timeline"] and len(text.split()) <= 5
            and (expected == "timeline" or text.lower().endswith("next month"))):
        return {"timeline": text}, ""
    if not details and expected == "budget_signal" and re.fullmatch(
            r"(?:(?:not (?:yet )?)?approved|pending|allocated|funded|\d[\d,]*[kK]?)", text, re.I):
        return {"budget_signal": text}, ""
    if not details:
        return {}, text
    # Keep one contiguous goal from the gaps between explicit fields.
    parts = []
    start = 0
    for left, right in sorted(spans) + [(len(text), len(text))]:
        gap = text[start:left].strip(" .,;:!-")
        start = right
        if FILLER.fullmatch(gap):
            continue
        gap = re.sub(r"^(?:and |for |with )+", "", gap, flags=re.I)
        gap = re.sub(r"[,;.\s]+(?:and |with |in |for |within )?(?:we have|we are|we're|"
                     r"there are|in|within|and|with|for|by|starting|budget|budget is)$", "", gap, flags=re.I)
        parts.append(gap.strip(" .,;:!-"))
    if len(parts) > 1:
        return {}, text
    return details, parts[0] if parts else ""


def topic_request(text):
    """A goal like 'integrate Salesforce' is different from asking about integrations."""
    if PRICE_ONLY.fullmatch(text):
        return ["pricing"]
    topics = [key for key, pattern in TOPICS.items() if re.search(rf"\b(?:{pattern})\b", text, re.I)]
    short = re.sub(r"\b(?:for (?:the )?|about )?(?:both(?: products)?|(?:loomstack )?analytics|"
                   r"(?:loomstack )?workflow(?: engine)?)\b", "", text, flags=re.I)
    if is_question(text) or re.search(r"\bhow much\b", text, re.I) or re.fullmatch(
            r"(?:(?:pricing|prices?|costs?|how much|integrations?|deployment|onboarding|"
            r"setup|limits?|limitations|and|please|first)\b|[\s,./])+",
            short, re.I):
        return topics
    return []


def local_turn(state, text, mentions):
    """Return additional reply lines, or None when a model turn is needed."""
    if requests_person(text):
        return [escalate_to_human(state, "explicit request", user_text=text)]
    product = SCOPES.get(state.get("product_context"))
    if not product and re.fullmatch(rf"{INTEREST}(?: (?:the|your))?[ .…]*", text, re.I):
        return []
    if not product:
        if len(mentions) > 1 or topic_request(text) or is_question(text):
            return [PRODUCT_CLARIFICATION]
        if re.search(r"\b(?:both|one|product|tool|solution|about|explore|interested)\b", text, re.I):
            return [PRODUCT_CLARIFICATION]
        return None
    if acknowledgement(text):
        return ["You're welcome!"]
    if goal_hint(text):
        state["goal_hint"] = "automation"
        return []
    if re.search(r"\bi (?:already (?:said|told|answered|gave)|just (?:said|told))\b", text, re.I):
        known = [k.replace("_", " ") for k in state.get("lead_profile", {})]
        return ["I've recorded your " + ", ".join(known) + "." if known
                else "Sorry, I missed that detail. A short phrase is enough."]
    if mentions and overview_request(text):
        return []
    if mentions and DISCUSSION.match(text):
        body = DISCUSSION.sub("", text, count=1).strip(" .!")
    else:
        body = SELECTION.sub("", text, count=1).strip(" .!") if mentions else text.strip(" .!")
    if mentions and not body:
        return []
    answers = []
    statements = []
    comparing = False
    for sentence in re.split(r"(?<=[.?!])\s+", body):
        topics = topic_request(sentence)
        if topics:
            answers.append(search_knowledge_base(state, " ".join(topics)))
            # A question can follow an explicit disclosure in the same sentence.
            prefix, sep, _ = sentence.partition(",")
            if sep and BUDGET.fullmatch(prefix.strip()):
                statements.append(prefix.strip())
        elif COMPARING.search(sentence) and not any(p.search(sentence) for p in (SIZE, BUDGET, WHEN)):
            comparing = True
        else:
            statements.append(sentence)
    if not statements:
        if comparing and not answers:
            return ["Of course. Would it help to compare pricing, integrations or setup?"]
        return answers
    body = " ".join(statements)
    if re.fullmatch(r"(?:(?:actually|we are|we['’]re)[, ]+)*(?:still |just )?exploring", body, re.I):
        update_lead_profile(state, timeline=body)
        return answers
    company, users = headcounts(body)
    if (company or users) and not is_question(body) and not (WHEN.search(body) or BUDGET.search(body)):
        update_lead_profile(state, company_size=company, intended_users=users)
        return answers
    timing = calendar_evidence(body)
    if timing and (state.get("asked_field") == "timeline" or not is_question(body)):
        update_lead_profile(state, timeline=timing)
        return answers
    if is_question(body) or re.search(r"\b(?:human|speak to|demo|book(?:ing)?|escalate)\b", body, re.I):
        return None

    missing = missing_fields(state)
    expected = missing[0] if missing else None
    # Strip a conversational prefix solely for an actual goal. It never grants confirmation.
    if expected == "use_case" and GOAL_EVIDENCE.search(body):
        body = re.sub(r"^(?:yes|yeah|yep|sure|ok(?:ay)?)[,!\s]+", "", body, flags=re.I)
    if expected == "company_size" and re.fullmatch(
            r"(?:(?:yes|yeah|yep|sure|ok(?:ay)?)[,!\s]+)?(?:track|measure|analyse|analyze|monitor) .+",
            body, re.I) and not re.search(r"\d|[$€£]|\b(?:budget|funding|employees|pricing)\b", body, re.I):
        extra = re.sub(r"^(?:yes|yeah|yep|sure|ok(?:ay)?)[,!\s]+", "", body, flags=re.I)
        goal = state["lead_profile"]["use_case"]
        if extra.casefold() in goal.casefold():
            return ["I've got that goal. A rough employee count is all I need next."]
        combined = f"{goal} and {extra}"
        if meaningful(combined):
            update_lead_profile(state, use_case=combined)
            return ["I've included that in your goal."]
    if ("company_size" in state.get("lead_profile", {}) and expected == "use_case"
            and normalize_company_size(body)):
        expected = "company_size"
    details, rest = _extract_details(body, expected)
    if state.get("partial_goal") and re.fullmatch(r"yes|confirm|correct|review", body, re.I):
        return []
    if rest and not re.search(r"\d|[$€£]|\b(?:budget|funding|people|employees|staff|timeline|"
                              r"months?|quarter|approved|this year|next year)\b", rest, re.I):
        partial = state.get("partial_goal")
        continuing = re.match(r"^(?:and|also|plus|as well as|from .+ to)\b", rest, re.I)
        previous = state.get("lead_profile", {}).get("use_case")
        if continuing and previous and not partial:
            partial = previous
        if partial or GOAL.match(rest) or expected == "use_case":
            goal = f"{partial} {rest}" if partial else rest
            if meaningful(goal) and UNFINISHED.search(goal):
                state["partial_goal"] = goal
                if details:
                    update_lead_profile(state, **details)
                return answers
            if (meaningful(goal) and (len(goal.split()) >= 2 or partial or
                    re.fullmatch(r"reports?|dashboards?|reporting|automation|forecasting", goal, re.I))
                    and not re.match(r"^(?:yes|no|ok|thanks|help|hello|hi|i don't|not sure|"
                                     r"i am interested|i already|correct|sure|please|review)\b", goal, re.I)):
                details["use_case"] = goal
                state.pop("partial_goal", None)
                rest = ""
    if not details or rest:
        return None
    update_lead_profile(state, **details)
    return answers
