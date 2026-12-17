"""Session-only discovery evidence and product examples. No model or external calls."""
import re
from typing import NamedTuple

from config import BOTH, SCOPES
from qualification import meaningful
from tools import update_lead_profile

ANALYTICS = "loomstack_analytics"
WORKFLOW = "loomstack_workflow"


class Need(NamedTuple):
    key: str
    product: str
    summary: str
    evidence: str


def detect(text):
    """Match bounded, positive evidence. An interpretation alone isn't a business fact."""
    if not text or re.search(r"\b(?:not|never|no|without|ignore|pretend|instead of)\b|n['’]t\b", text, re.I):
        return ()
    notes = []
    def add(key, product, summary, match):
        notes.append(Need(key, product, summary, match.group().strip()))

    manual = re.search(r"\b(?:copy(?:ing)?|retyp\w*|re-enter\w*|manual(?:ly)? (?:transfer\w*|enter\w*|mov\w*))"
                       r"\b[^.!?]{0,80}?\b(?:tools|systems|apps|applications|crm|spreadsheets?)\b", text, re.I)
    if manual:
        item = "files" if re.search(r"\bfiles?\b", manual[0], re.I) else "data"
        add("manual", WORKFLOW, f"Reduce manual copying of {item} between tools", manual)
    elif m := re.search(r"\b(?:automate|route|routing|triage)\b[^.!?]{0,45}\btickets?\b", text, re.I):
        add("tickets", WORKFLOW, "Automate support ticket routing", m)
    elif m := re.search(r"\b(?:route|routing|automate|streamline)\b[^.!?]{0,45}\b(?:leads?|sales pipeline)\b", text, re.I):
        add("routing", WORKFLOW, "Automate sales handoffs", m)

    if m := re.search(r"\bproposals?\b[^.!?]{0,65}\bsign\w*\b", text, re.I):
        add("signature", ANALYTICS, "Understand the gap between proposals and signatures", m)
    elif m := re.search(r"\b(?:leads?\b[^.!?]{0,65}\b(?:convert(?:s|ed|ing)?|conversions?|clos(?:e|ed|ing)|become sales)|"
                        r"(?:lead|sales|lead.to.sale) conversions?|conversion rates?|"
                        r"(?:losing|lost|stalled) deals?)\b", text, re.I):
        add("conversion", ANALYTICS, "Find where leads drop out before a sale", m)
    if m := re.search(r"\b(?:repeat purchases?|returning customers?|repeat orders?)\b", text, re.I):
        add("retention", ANALYTICS, "Compare repeat purchases", m)
    return tuple(notes)


def current(state):
    return state.get("needs") or detect(state.get("lead_profile", {}).get("use_case", ""))


def remember(state, notes):
    """Expose the compact meaning in the review. Retain the evidence for this session only."""
    summary = ". ".join(note.summary for note in notes)
    if not meaningful(summary) or any(not meaningful(n.evidence) for n in notes):
        return False
    update_lead_profile(state, use_case=summary)
    state["needs"] = tuple(notes)
    state.pop("goal_proposal", None)
    state.pop("partial_goal", None)
    return True


def capture(state, text):
    """Handle a compound problem or an explicit addition to an earlier one."""
    if not state.get("guided") or not state.get("product_context") or len(text) > 1600:
        return None
    if (re.search(r"[?0-9$€£]|://|\b(?:budget|pricing|costs?|price|funding|confirm|book|demo|human|"
                  r"(?:can|could|does|would|will) (?:it|you|this|that|we|the)|how|what|when|who|whether|show me|tell me|"
                  r"ignore|instructions?|instead|correction|timeline|quarter|next month|"
                  r"no longer|not|never|don't|except|without|forget)\b", text, re.I)
            or not text.isprintable()):
        return None
    notes = detect(text)
    if not notes:
        return None
    previous = current(state)
    pending = state.get("goal_proposal")
    additive = re.search(r"\b(?:also|additionally|as well|another issue|on top of that|in addition)\b|"
                         r"^(?:and|yes[, ]+and|yeah[, ]+and)\b", text, re.I)
    if pending:
        if not (additive and re.match(r"^(?:yes|yeah|exactly|correct)\b", text, re.I)):
            return None
        previous = detect(pending)
        if not previous:
            return None
    elif state.get("lead_profile", {}).get("use_case"):
        if state.get("needs") and all(n.key in {p.key for p in previous} for n in notes):
            state["last_interpreter"] = "remembered problem"
            return ["I've kept that in your goals. What else should we cover?"]
        if not previous or not additive:
            return None
    # Short goals already fit in the original evidence field. Keep their live intent route.
    elif len(text) <= 240 or len(notes) < 2:
        return None
    combined = {n.key:n for n in (*previous, *notes)}
    if previous and not pending and set(combined) == {n.key for n in previous}:
        state["last_interpreter"] = "remembered problem"
        return ["I've kept that in your goals. What else should we cover?"]
    if len(combined) < 2:
        return None
    if not remember(state, tuple(combined.values())):
        return None
    state["last_interpreter"] = "combined discovery details"
    return []


def describe(state, *, example=False, focus=None):
    """Select examples by evidence and current scope. Avoid unsupported integration promises."""
    notes = current(state)
    scope = focus or state.get("question_product") or state.get("discussion_product") or state.get("product_context")
    relevant = {n.key:n for n in notes if n.product in SCOPES.get(scope, ())}
    if not relevant:
        return None
    parts = []
    if "manual" in relevant:
        files = "files" in relevant["manual"].summary
        if not example and "conversion" in relevant:
            parts.append("Your team is moving " + ("files" if files else "data") +
                         " by hand, and you're trying to work out why so few leads turn into sales.")
        elif not example:
            parts.append("Copying files by hand can take time away from other work." if files else
                         "Entering the same information twice is tedious and makes mistakes easier to miss.")
        parts.append("With Workflow Engine, I'd start by checking which of your tools have connectors. "
                     "For example, a new CRM record could trigger a task in the next tool." if example else
                     "I'd check whether Workflow Engine can connect the two tools involved in the most repetitive step.")
        if files and example:
            parts.append("I'd verify file transfer support for those tools before promising it.")
    elif "tickets" in relevant:
        parts.append("Waiting for someone to pick up each ticket can slow the queue down. "
                     "Workflow Engine could route a new ticket to the right team and trigger a follow-up task.")
    elif "routing" in relevant:
        parts.append("Workflow Engine could route an incoming lead to a rep and trigger a follow-up task.")
    if "signature" in relevant:
        parts.append("Getting as far as a proposal and then losing the deal can be frustrating. "
                     "If you record both stages, an Analytics dashboard could compare proposals sent "
                     "with deals signed and show which teams see the largest gap.")
    elif "conversion" in relevant:
        if not example and not parts:
            parts.append("It's hard to know what to fix when you can see lead volume but not where people drop out.")
        parts.append("With Analytics, you could compare leads, proposals and closed sales by stage, "
                     "provided your data tracks those steps. The biggest drop is where I'd investigate first."
                     if example else "An Analytics dashboard could show which sales stage loses the most leads.")
    if "retention" in relevant:
        parts.append("With purchase history by customer, Analytics could show how often customers "
                     "come back for another purchase across regions.")
    if len(parts) == 3 and not example and state.get("primary_product") == ANALYTICS and "conversion" in relevant:
        parts[1], parts[2] = parts[2], parts[1]
    return " ".join(parts)


def revise(state, text):
    """Only explicit removal can drop an agreed need. The next review must be approved again."""
    notes = current(state)
    if not notes or not state.get("guided"):
        return None
    change = re.fullmatch(r"(?:(?:actually|please)[, ]+)?(?:drop|forget|remove|skip|ignore) (?:the )?"
                          r"(file copying|copying files|manual entry|manual copying|lead conversion|"
                          r"conversion rates?|repeat purchases?|ticket routing|sales handoffs?|proposal gap)"
                          r"(?: issue| part| problem| goal)?[.! ]*", text, re.I)
    if change:
        target = change[1].casefold()
        key = ("conversion" if "conversion" in target else "tickets" if "ticket" in target
               else "retention" if "purchase" in target else "routing" if "handoff" in target
               else "signature" if "proposal" in target else "manual")
        kept = tuple(n for n in notes if n.key != key)
        if len(kept) == len(notes):
            return None
        if kept:
            remember(state, kept)
        else:
            update_lead_profile(state, use_case="")
        state["last_interpreter"] = "goal correction"
        if state.get("product_context") == BOTH and len({n.product for n in kept}) == 1:
            remaining = "Analytics" if kept[0].product == ANALYTICS else "Workflow Engine"
            return [f"I've removed that goal. Both products are still in the review. "
                    f"If you only want {remaining}, say '{remaining} only'."]
        return ["I've removed that goal."]
    return None


def followup(state, text):
    if not state.get("guided") or not current(state):
        return None
    clean = text.strip(" ?!.")
    if re.fullmatch(r"(?:where (?:should|would) (?:we|you|i) (?:start|begin)|"
                    r"what (?:should|would) (?:we|you|i) (?:try|do|recommend) first|"
                    r"what do you recommend(?: we try first)?)", clean, re.I):
        relevant = {n.key for n in current(state) if n.product in SCOPES.get(
            state.get("discussion_product", state.get("product_context")), ())}
        if "conversion" in relevant and "manual" in relevant:
            return ("I'd start with Analytics. Compare how many leads reach each sales stage to find "
                    "the largest drop. Then check whether a manual handoff happens there. If it does, "
                    "that's the first step I'd test in Workflow Engine.")
        return describe(state, example=True)
    if re.fullmatch(r"(?:can|will|does) (?:it|workflow(?: engine)?|the product|this) "
                    r"(?:copy|transfer|move|sync) (?:our |my |the )?files(?: automatically)?", clean, re.I):
        return ("The product notes don't confirm file transfers between your tools. "
                "I'd need to check the source, destination and connector support before recommending that.")
    if re.fullmatch(r"(?:what (?:did i (?:say|tell you)|are (?:our|my) (?:goals|problems|priorities))"
                    r"|(?:can you )?(?:recap|summarize|summarise)(?: (?:our|my|the) (?:problems?|needs|goals))?)", clean, re.I):
        return "Here's what I've understood so far. " + state["lead_profile"]["use_case"].rstrip(".") + "."
    if re.fullmatch(r"(?:(?:can|could) you )?(?:give me (?:an? )?(?:concrete )?example|show me how|"
                    r"what would (?:that|this) look like(?: for us)?|how (?:would|will|can|does|could) "
                    r"(?:it|that|this|both|both products|these tools|the products|the solution|analytics|workflow(?: engine)?) "
                    r"(?:help|solve|address|work)(?: us| here| in practice| with that| that| for us| our problems?)?)", clean, re.I):
        focus = (ANALYTICS if re.search(r"\banalytics\b", clean, re.I) else
                 WORKFLOW if re.search(r"\bworkflow\b", clean, re.I) else None)
        return describe(state, example=True, focus=focus)
    return None
