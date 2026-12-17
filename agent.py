"""One local interpretation and optional conversational line, validated before rendering."""

from copy import deepcopy
import timing
import guided
import problem_memory
import live_timing
import http.client
import json
import re

from config import (ANALYTICS_ENTERPRISE_SEATS, ANALYTICS_MIN_SEATS, ANALYTICS_PRICE, BOTH,
                    PRODUCTS, SCOPES, product_names)
from discovery import (DISCUSSION, GOAL_EVIDENCE, PRICE_ONLY, SELECTION, acknowledgement, dialogue_repair, paired_counts, is_question, local_turn,
                       contextual_update, overview_request, paired_goal, product_followup, product_mentions, topic_request)
from interpretation import LEAN_SCHEMA, TURN_SCHEMA, apply_turn, decode, messages_for
from wording import checked_line, checked_reflection
from qualification import (FIELDS, MONEY, SIZES, MIN_USER_MESSAGES, confirm, confirmed, count_conflict, count_pair, invalidate, lacks_funding,
                           missing_fields, normalize_company_size, qualified, ready_for_review, snapshot)
from tools import (AVAILABLE_TOOLS, ESCALATION, PARAMETERS, PRODUCT_CLARIFICATION, TOOL_SCHEMAS, update_lead_profile,
                   assign_presales_engineer, identify_product_context, score_lead,
                   search_knowledge_base)

MODEL = "llama3.1:8b"
CONNECT_SECONDS = 3
TIMEOUT_SECONDS = 120
MAX_TOOL_LOOPS = 4
FAILURE = ("I couldn't interpret that reply reliably. Try a short phrase or reword it. "
           "I haven't saved changes from this turn.")
NETWORK_FAILURE = ("I couldn't reach the local model. Check Ollama and retry. "
                   "I haven't saved changes from this turn.")


def build_system_prompt():
    catalog = {key: item["display_name"] for key, item in PRODUCTS.items()}
    return f"""You are Nova's tool planner. Today is {timing.today()}. Catalog: {catalog}.
Use function calls. Only the application writes the user-facing reply.
Select an explicitly named product or both products together. Only use search_knowledge_base for a product question,
never for a product selection or a discovery answer. Answer product questions
using pricing, integrations, deployment, onboarding or limits as query keywords.
Use update_lead_profile for new discovery details and corrections. Copy short exact
substrings of the last user message only. A fragment can answer the previous question.
Preserve spelling and capture multiple fields together. Do not infer missing values.
Use escalate_to_human for human requests. The application handles review, confirmation,
scoring, matching and booking. When finished stop calling tools. Never invent outcomes."""


def call_ollama(messages, *, schema=None, limit=320, timeout=TIMEOUT_SECONDS, keep_alive=None, question=False):
    mode = {} if question else ({"format": schema} if schema else {"tools": TOOL_SCHEMAS})
    if keep_alive:
        mode["keep_alive"] = keep_alive
    options = {"temperature": 0, "num_predict": limit}
    if question:
        options.update(temperature=0.35, stop=["?"])
    payload = json.dumps({"model": MODEL, "messages": messages, **mode,
                          "stream": False, "options": options})
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=CONNECT_SECONDS)
    try:
        connection.connect()
        connection.sock.settimeout(timeout)
        connection.request("POST", "/api/chat", payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise http.client.HTTPException("Ollama request failed")
        return json.loads(response.read())
    finally:
        connection.close()


def is_affirmation(text):
    # Keep question marks, negations and corrections out of the acceptance grammar.
    words = re.sub(r"[,.!\s]+", " ", text.strip().lower().replace("’", "'")).strip()
    return bool(re.fullmatch(
        r"yes|confirmed|correct|(?:yes )?that's correct|"
        r"(?:(?:yes|(?:this|that|it) looks (?:good|right|correct)) )?"
        r"(?:i )?confirm(?: confirm){0,2}(?: please| that works)?", words))


def execute_tool_call(call, session_state, user_text=None):
    """Validate the entire schema before invoking a tool exactly once."""
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        return "Invalid tool call."
    name = fn.get("name")
    args = fn.get("arguments", {})
    if not isinstance(name, str) or name not in AVAILABLE_TOOLS or not isinstance(args, dict):
        return "Invalid tool or arguments."
    params = PARAMETERS[name]
    if (args.keys() - params["properties"].keys() or set(params["required"]) - args.keys()
            or any(not isinstance(v, str) or len(v) > 240 for v in args.values())):
        return "Invalid tool arguments."
    if name == "escalate_to_human":
        return AVAILABLE_TOOLS[name](session_state, **args, user_text=user_text)
    if user_text is not None:
        if name == "identify_product_context" and (session_state.get("question_product")
                or product_mentions(user_text, session_state.get("product_context")) != [args["product_key"]]):
            return "Keep the prospect's current product selection."
        if name == "update_lead_profile":
            # Never let invented model prose (e.g. a name or URL) enter a review.
            quotes = {}
            for key, value in args.items():
                if key == "timeline_group":
                    continue
                match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", user_text, re.I)
                if match and value.strip():
                    if key == "budget_signal" and any(
                            amount.start() < match.end() and match.start() < amount.end()
                            and not (match.start() <= amount.start() and amount.end() <= match.end())
                            for amount in re.finditer(MONEY, user_text, re.I)):
                        continue  # A quoted prefix could silently discard the scale or cents.
                    quotes[key] = match.group()
            if "timeline" in quotes and "timeline_group" in args:
                quotes["timeline_group"] = args["timeline_group"]
            args = quotes
            if not args:
                return "Use exact quotes from the latest message."
    return AVAILABLE_TOOLS[name](session_state, **args)


def _clarify_timing(state):
    base = timing.today()
    alternatives = state.pop("timing_choices", None)
    previous = state.get("clarification", {})
    options = alternatives or previous.get("options") or [timing.month_after(base, n) for n in (1, 3)]
    attempt = previous.get("attempt", 0) + 1
    if alternatives and alternatives != previous.get("options"):
        attempt = 1
    state["clarification"] = {"field": "timeline", "options": options, "attempt": attempt}
    reason = state.pop("timeline_issue", "I'm not sure which month you mean.")
    if alternatives and attempt == 1:
        if reason == "That's a useful window.":
            return (f"You're thinking of {options[0]} to {options[1]}. "
                    "Which end of that range should I use for planning, or is there a month in between?")
        return f"{reason} Should I use {options[0]} or {options[1]} as your target?"
    if attempt == 1:
        return (f"{reason} Do you mean {options[0]}, about three months from now "
                f"({options[1]}), or a different month?")
    if attempt == 2:
        return (f"Could you name a month and year, like {timing.month_after(base, 1)}? "
                "If you haven't decided, you can say 'still exploring'.")
    return ("We can leave the timing open for now. Say 'still exploring' if there's no deadline, "
            "or give me a target month when you have one.")


def _follow_up(state, field, previous, draft=None):
    state["asked_field"] = field
    repeated = previous is not state and previous.get("asked_field") == field
    if field != "timeline":
        state.pop("clarification", None)
    scope = state["product_context"]
    profile = state.get("lead_profile", {})
    if field == "user_scope":
        employees, users = count_conflict(state)
        if repeated:
            return ("I still need to reconcile those counts. You can say 'includes contractors', "
                    "or correct either number with 'employees' or 'users'.")
        total = f"up to {employees}" if state["raw_details"]["company_size"] in SIZES else str(employees)
        return (f"I have {users} intended users and {total} employees. "
                "Do the users include contractors, or should I change one of the counts?")
    if (state.get("guided") and field == "company_size" and not state.get("intended_users")
            and profile.get("use_case") != previous.get("lead_profile", {}).get("use_case")
            and state.get("last_interpreter") != "prospect accepted proposed goal"
            and (context := problem_memory.describe(state))):
        question = guided.ask(call_ollama, state, field, "Roughly how many people work at your company?")
        return f"{context} {question}"
    if (field == "company_size" and scope == BOTH and not repeated and not state.get("intended_users")
            and paired_goal(profile.get("use_case", ""))):
        return ("Workflow Engine could route new leads to the right sales rep. "
                "Analytics could then show how many of those leads convert. "
                "Roughly how many people work at your company?")
    if (draft and not repeated and not state.get("timeline_issue") and not state.get("goal_hint")
            and not (field == "company_size" and state.get("intended_users"))):
        goal = profile.get("use_case") if field == "company_size" else None
        line = checked_line(draft, field, goal)
        if line:
            state["last_wording"] = "Llama follow-up"
            return line
    if field == "use_case":
        if repeated and not state.get("goal_hint") and not state.get("discussion_product"):
            if scope == "loomstack_analytics" and profile.get("company_size"):
                if profile.get("budget_signal"):
                    return "Before we review, what decision would you like the data to help you make?"
                if profile.get("timeline"):
                    return "Which metric would you want on your first dashboard?"
                return "What would you like to accomplish with Analytics? Tracking lead conversions is one example."
            return ("Could you give me an example of what you want to accomplish? "
                    "A short answer like 'track lead conversions' or 'sync tickets' works.")
        if scope == BOTH and state.get("discussion_product"):
            return PRODUCTS[state["discussion_product"]]["opening_question"]
        if state.get("goal_hint") == "automation":
            return ("For example, you could move a new lead into your CRM without copying it by hand. "
                    "Which tools or tasks would you like to connect?")
        if scope == BOTH:
            return "What would you like to automate, and what would you like to measure?"
        if previous.get("product_context") != scope:
            return guided.ask(call_ollama, state, field, PRODUCTS[scope]["opening_question"])
        return "What would you like to accomplish with it?"
    if field == "company_size":
        if state.get("intended_users"):
            return (f"I have {state['intended_users']} intended users. "
                    "How many employees are there across the whole company, including other teams?")
        if repeated:
            if profile.get("use_case") != previous.get("lead_profile", {}).get("use_case"):
                return "How many employees are there across the company?"
            return "I'm looking for the total employee count across all teams. An estimate like 'about 100' works."
        goal = profile["use_case"]
        question = guided.ask(call_ollama, state, field, "Roughly how many people work at your company?")
        if goal == previous.get("lead_profile", {}).get("use_case"):
            return question
        reflection = checked_reflection(draft, goal)
        if reflection:
            state["last_wording"] = "Llama reflection"
            return f"{reflection} {question}"
        focus = state.get("discussion_product", scope)
        intent = state.get("_goal_intent")
        if (intent == "conversion" and "loomstack_analytics" in SCOPES[focus]
                and re.search(r"\b(?:deals?|leads?|convert\w*|conversions?|funnel|pipeline)\b", goal, re.I)):
            return ("You could compare how many leads move from a first call to a closed sale. " + question)
        if (intent == "automation" and "loomstack_workflow" in SCOPES[focus]
                and re.search(r"\b(?:manual\w*|retyp\w*|copy\w*|duplicate\w*|data entry)\b", goal, re.I)):
            return ("A useful first step is to find where someone has to enter the same information twice. "
                    + question)
        if "loomstack_analytics" in SCOPES[focus] and re.search(r"\b(?:repeat purchases?|returning customers?)\b", goal, re.I):
            return "You could compare how often customers come back for another purchase. " + question
        if ("loomstack_analytics" in SCOPES[focus] and re.search(r"\bcustomers?\b", goal, re.I)
                and re.search(r"\b(?:convert\w*|conversions?)\b", goal, re.I)):
            return "You could compare conversion rates across customer segments. " + question
        if ("loomstack_analytics" in SCOPES[focus] and
                re.search(r"\b(?:conversions?|convert\w*|lead[- ]to[- ]sale[s]?)\b", goal, re.I)):
            return ("For Analytics, a useful starting point is the percentage of leads that turn into sales. "
                    + question)
        if "loomstack_workflow" in SCOPES[focus]:
            if re.search(r"\b(?:tools|systems|apps|applications)\b", goal, re.I):
                return "Connecting your tools sounds like the priority. " + question
            if re.search(r"\bleads?\b", goal, re.I):
                return ("I'd start by looking at how new leads get to the right salesperson. "
                        + question)
            if re.search(r"\btickets?\b", goal, re.I):
                return "It can help to map out who picks up each ticket first. " + question
        elif re.search(r"\bcustomers?\b", goal, re.I):
            return "You could start by comparing customer trends over time. " + question
        return question
    if field == "timeline":
        if repeated or state.get("timeline_issue"):
            return _clarify_timing(state)
        return guided.ask(call_ollama, state, field, "When would you like to start? A rough timeframe is fine.")
    if repeated:
        return "I'm not sure whether funding is set. Do you have an amount in mind, approval, or no budget yet?"
    if profile["timeline"] == "exploring":
        return "Would pricing help you compare options, or do you have a budget in mind?"
    return guided.ask(call_ollama, state, field, "Have you set a budget, or would it help to see pricing first?")


def _review_or_question(state, previous=None, draft=None):
    if not state.get("product_context"):
        return PRODUCT_CLARIFICATION
    if state.get("partial_goal"):
        return "Go on, what would you like to do? I'll keep the first part."
    missing = missing_fields(state)
    if missing:
        return _follow_up(state, missing[0], previous or state, draft)
    state.pop("asked_field", None)
    state.pop("clarification", None)
    product = product_names(state["product_context"])
    raw = state.get("raw_details", {})
    profile = state["lead_profile"]
    labels = {"use_case": "Use case", "company_size": "Company size", "timeline": "Timeline",
              "budget_signal": "Budget"}
    displayed = {k: raw.get(k, profile[k]) for k in FIELDS}
    group = profile["timeline"].replace("_", " ")
    if state.get("timeline_label"):
        label = state["timeline_label"]
        if displayed["timeline"].casefold() != label.casefold():
            displayed["timeline"] += f" ({label})"
    elif displayed["timeline"].casefold() != group:
        group = {"this year": "later", "this quarter": "within three months"}.get(group, group)
        displayed["timeline"] += f" (interpreted as {group})"
    if not normalize_company_size(displayed["company_size"]):
        displayed["company_size"] += f" (interpreted as {profile['company_size']} people)"
    if profile["budget_signal"] == "unfunded" and not lacks_funding(displayed["budget_signal"]):
        displayed["budget_signal"] += " (interpreted as no funding)"
    details = "\n".join(f"- {labels[k]}: {displayed[k]}" for k in FIELDS)
    if state.get("intended_users"):
        details += f"\n- Intended users: {state['intended_users']}"
        if state.get("external_users_for") == count_pair(state):
            details += " (includes external users)"
    if state["user_turns"] + 1 < MIN_USER_MESSAGES:
        return (f"Here's what I captured for {product}.\n{details}\n"
                "Any changes before the final review? Reply 'review' to continue.")
    state["pending_review"] = snapshot(state)
    return (f"Please review what I've understood about your plans for {product}.\n{details}\n"
            "Does that look right? Say 'confirm' or tell me what to change.")


def _reply(previous, state, answers, text, prior_review=None):
    """Keep factual answers separate from the decision to ask another question."""
    draft = state.pop("_draft", None)
    if ESCALATION in answers:
        return "\n\n".join(answers)
    if state.get("last_interpreter") in ("offline clarification", "budget clarification", "seat clarification") and answers:
        return "\n\n".join(answers)
    scope = state.get("product_context")
    if not scope:
        if topic_request(text) == ["pricing"]:
            state["awaiting_price_product"] = True
            return ("Of course. Which prices would you like to see, Workflow Engine, "
                    "Analytics or a comparison of both?")
        return PRODUCT_CLARIFICATION
    if state.pop("awaiting_price_product", False) and not answers and not state.get("lead_profile"):
        answers = [search_knowledge_base(state, "pricing")]
    keys = SCOPES.get(scope, ())
    changed = previous.get("product_context") != state.get("product_context")
    profile = state.get("lead_profile", {})
    old = previous.get("lead_profile", {})
    parts = []
    if (draft and answers and not ready_for_review(state) and
            any(fact in line for key in keys for fact in PRODUCTS[key]["knowledge_base"].values()
                for line in answers)):
        acknowledgment = checked_line(draft)
        if acknowledgment:
            parts.append(acknowledgment)
            state["last_wording"] = "Llama acknowledgment"
        draft = None
    if state.pop("_intro_only", False):
        state["asked_field"] = "use_case"
        return answers[0]
    if keys and changed and (not answers or SELECTION.match(text)):
        if scope == BOTH:
            parts.append("Loomstack Workflow Engine automates tasks across tools like your CRM and support desk. "
                         "Loomstack Analytics helps you see trends in sales and operations dashboards.")
        else:
            parts.append(PRODUCTS[scope]["description"])
    elif scope == BOTH and not answers and profile == old and product_mentions(text, scope) == [BOTH]:
        parts.append("For example, you could use Workflow Engine to route new leads to sales reps "
                     "and Analytics to compare conversion rates across teams.")
        if not profile:
            return parts[0] + " Would you like to compare pricing, setup or integrations?"
    if any(PRODUCTS[key]["knowledge_base"]["pricing"] in line for key in keys for line in answers):
        if (state["product_context"] == "loomstack_workflow"
                and re.search(r"\b(?:options|compare|comparing|review|exploring)\b", text, re.I)):
            parts.append("If you're comparing plans, a good starting point is how many workflows you need.")
        users = state.get("intended_users")
        analytics_price = PRODUCTS["loomstack_analytics"]["knowledge_base"]["pricing"]
        if users and users < ANALYTICS_ENTERPRISE_SEATS and any(analytics_price in line for line in answers):
            seats = max(users, ANALYTICS_MIN_SEATS)
            basis = f"{seats} seats" if seats == users else f"the minimum of {seats} seats"
            answers = [*answers, f"For {basis}, the Analytics estimate is ${seats * ANALYTICS_PRICE:,} "
                       "per month at the listed rate."]
        elif "company_size" in profile and not users:
            answers = [*answers, "For an estimate, count just the people who'd use the product. "
                       "That could be fewer than your total headcount."]
    parts.extend(answers)
    if state.get("timeline_label") and previous.get("timeline_label") != state["timeline_label"]:
        parts.append(f"I understand your target start as {state['timeline_label']}.")
    elif (profile.get("timeline") == "next_month" and old.get("timeline") != "next_month"
            and missing_fields(state)):
        parts.append("I'll take next month as your target start.")
    if (profile.get("budget_signal") != old.get("budget_signal")
            and lacks_funding(profile.get("budget_signal", ""))):
        parts.append("That's fine. You don't need a budget in place to explore your options.")
    # Keep a size disclosure and a simultaneous implementation question independent.
    # If a goal is still outstanding, let the prospect explore the product first.
    size_changed = profile.get("company_size") != old.get("company_size")
    if not profile.get("use_case") and not parts and not changed and not count_conflict(state):
        if (profile.get("budget_signal") and re.fullmatch(MONEY, profile["budget_signal"], re.I)
                and profile["budget_signal"].casefold() in text.casefold()):
            if profile.get("budget_signal") == old.get("budget_signal"):
                return f"Yes, I've kept the full amount of {profile['budget_signal']}."
            return (f"I have {profile['budget_signal']} for the budget. "
                    "I'll need your business goal before I can score the fit.")
        if (state.get("timeline_label") and state["timeline_label"] == previous.get("timeline_label")
                and (window := timing.calendar_window(text)) and window.label == state["timeline_label"]):
            return f"Yes, I have {state['timeline_label']} as your target."
        if (profile.get("company_size") and not size_changed and not profile.get("timeline")
                and normalize_company_size(text.strip(" .!")) and state.get("intended_users")):
            return "Thanks for confirming the headcount. " + _follow_up(state, "timeline", previous)
    if (state.get("intended_users") and profile.get("company_size")
            and state.get("intended_users") != previous.get("intended_users")):
        count = re.search(r"\d[\d,]*", state["raw_details"]["company_size"])
        if count and normalize_company_size(state["raw_details"]["company_size"]) and not re.search(
                r"[-+]", state["raw_details"]["company_size"]):
            parts.append(f"I've noted {count.group()} employees company-wide and "
                         f"{state['intended_users']} people who'll use the solution.")
    if size_changed and not profile.get("use_case") and not profile.get("timeline"):
        if answers and not re.search(r"\b(?:book(?:ing)?|demo)\b", text, re.I):
            return "\n\n".join(["Thanks, I've got the company size.", *parts])
        if old.get("company_size"):
            return "I've updated the headcount. " + _follow_up(state, "timeline", previous)
    wants_demo = re.search(r"\b(?:book(?:ing)?|demo)\b", text, re.I)
    if (state.get("last_interpreter") == "booking check" and state.get("asked_field") == "timeline"
            and not state.get("clarification")):
        return "\n\n".join([*parts, "When are you hoping to start? A rough timeframe is fine."])
    if not answers or profile != old or ready_for_review(state) or wants_demo or count_conflict(state):
        question = _review_or_question(state, previous, draft)
        if (state.get("guided") and prior_review and prior_review == state.get("pending_review")
                and state.get("last_interpreter") == "contextual update"
                and not re.search(r"\b(?:review|repeat|read back|summary)\b", text, re.I)):
            question = ("The details above are unchanged. Say 'confirm' to approve them "
                        "or tell me what you'd like to change.")
        parts.append(question)
    return "\n\n".join(dict.fromkeys(parts))


def _outcome(state):
    result = score_lead(state)
    if qualified(state):
        return result + "\n" + assign_presales_engineer(state)
    return (result + " This profile isn't eligible for a demo yet. A demo needs at least 2 points. "
            "We can revisit this when your timing, funding or team size changes.")


def _plan(conversation, state, text, verbose, first):
    """Compatibility path for tool-call responses, isolated from the JSON interpreter."""
    # Intermediate model messages and tool results are private to this turn.
    context = {"product": state.get("product_context"), "missing": missing_fields(state)}
    messages = [dict(conversation[0], content=conversation[0]["content"] +
                     "\nCurrent discovery state: " + json.dumps(context)), *conversation[1:]]
    answers = []
    seen = set()
    for index in range(MAX_TOOL_LOOPS):
        data = first if index == 0 else call_ollama(messages)
        msg = data.get("message") if isinstance(data, dict) and not data.get("error") else None
        if not isinstance(msg, dict) or msg.get("role", "assistant") != "assistant":
            raise ValueError("Invalid assistant message")
        calls = msg.get("tool_calls", [])
        if calls is None:
            calls = []
        if not isinstance(calls, list) or len(calls) > 12:
            raise ValueError("Invalid tool batch")
        if not calls:
            if not isinstance(msg.get("content"), str) or not msg["content"].strip():
                raise ValueError("Missing completion")
            # A small local model may reply in prose instead of calling the KB.
            keys = SCOPES.get(state.get("product_context"), ())
            if not answers and any(re.search(rf"\b{k}\b", text, re.I)
                                   for key in keys for k in PRODUCTS[key]["knowledge_base"]):
                answers.append(search_knowledge_base(state, text))
            return answers
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        for call in calls:
            signature = json.dumps(call, sort_keys=True)
            if signature in seen:
                raise ValueError("Repeated tool call")
            seen.add(signature)
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                raise ValueError("Malformed tool call")
            name = call["function"].get("name")
            if not isinstance(name, str) or name not in AVAILABLE_TOOLS:
                raise ValueError("Unknown tool")
            if verbose:
                print(f"    [tool] {name}")
            result = execute_tool_call(call, state, text)
            messages.append({"role": "tool", "tool_name": name, "content": result})
            if name == "search_knowledge_base" and is_question(text) and not result.startswith("Invalid"):
                answers.append(result)
            if name == "escalate_to_human":
                if result == ESCALATION:
                    return [*answers, ESCALATION]
                return answers or local_turn(state, text, product_mentions(text, state.get("product_context"))) or []
    raise ValueError("Tool loop limit")


def _timing_fragment(state, text):
    if state.get("asked_field") != "timeline" or topic_request(text):
        return False
    return not is_question(text) or bool(re.match(
        r"^(?:when (?:we|our|the|they|procurement)|maybe|sometime|after|once|later)\b", text, re.I))


def _external_scope(text, employees, users):
    match = re.fullmatch(
        r"(?:(?:yes|yeah)[, ]+)?(?:(?:the (?:count|users)|that|it|we|they|this|some|some of them|the rest) )?"
        r"(?:(?:are|include|includes|including|use|have) )?(?:(?:also|some|our|external|outside|other) )*"
        r"(?:(\d{1,9}) )?(?:contractors|partners|external users|outside users|consultants|freelancers)[.! ]*",
        text, re.I)
    return bool(match and (not match[1] or users - employees <= int(match[1]) <= users))


def _understand(conversation, state, text, mentions, verbose):
    uncertain = False
    followup = state.pop("_product_answer", None)
    if (state.get("guided") and state.get("product_context") == BOTH
            and not state.get("lead_profile")
            and re.search(r"\b(?:interested in|looking at|leaning towards?) (?:the )?analytics\b", text, re.I)
            and re.search(r"\b(?:intro(?:duction)? to|overview of|tell me about) (?:the )?(?:loomstack )?workflow\b", text, re.I)):
        state["last_interpreter"] = "primary interest and product overview"
        state["primary_product"] = "loomstack_analytics"
        state["_intro_only"] = True
        return ["Workflow Engine connects tools so a change in one can trigger a task in another. "
                "For example, a new lead in your CRM could start a follow-up task. "
                "Since Analytics is your main interest, what would you like to measure?"]
    revised = problem_memory.revise(state, text)
    if revised is not None:
        return revised
    combined = problem_memory.capture(state, text)
    if combined is not None:
        return combined
    if not state.get("goal_proposal") and (example := problem_memory.followup(state, text)):
        state["last_interpreter"] = "discovery follow-up"
        return [example]
    seats = state.pop("seat_proposal", None)
    if seats and state.get("asked_field") == "company_size":
        if is_affirmation(text) or re.fullmatch(r"yes[, ]+exactly[.!]?", text, re.I):
            update_lead_profile(state, intended_users=seats)
            state["last_interpreter"] = "seat clarification"
            return []
        if re.fullmatch(r"no|nope|not quite", text.strip(" .!"), re.I):
            state["last_interpreter"] = "seat clarification"
            return []
        if re.fullmatch(r"[1-9]\d{0,6}(?: users| people| seats)?[.!]?", text, re.I):
            update_lead_profile(state, intended_users=re.match(r"\d+",text).group())
            state["last_interpreter"] = "seat clarification"
            return []
    proposal = guided.pending_goal(state, text, is_affirmation(text))
    if proposal is not None:
        return proposal
    repair = dialogue_repair(state, text)
    if repair is not None:
        state["last_interpreter"] = "context clarification"
        return repair
    if followup:
        state["last_interpreter"] = "product follow-up"
        return [followup]
    selection = state.pop("_repeat_intro", None)
    if selection:
        state["last_interpreter"] = "catalog overview"
        return [PRODUCTS[selection]["description"] + " " + (
                "Would you like to see pricing or how setup works?" if state.get("lead_profile")
                else PRODUCTS[selection]["opening_question"])]
    context = contextual_update(state, text)
    if context is not None:
        state.pop("rollout_proposal", None)
        state.pop("number_pending", None)
        state["last_interpreter"] = ("budget clarification" if state.pop("_budget_unclear", False)
                                     else "seat clarification" if state.get("seat_proposal") else "contextual update")
        return context
    if state.get("guided") and state.get("asked_field") == "timeline" and (pair := paired_counts(text)):
        update_lead_profile(state, company_size=pair[0], intended_users=pair[1])
        state["last_interpreter"] = "count clarification"
        return [] if count_conflict(state) else ["I've got both counts. When would you like to start?"]
    number = state.pop("number_pending", None)
    if number and state.get("asked_field") == "timeline":
        if re.fullmatch(r"(?:employees|headcount|people|company size|staff)[.!]?", text, re.I):
            update_lead_profile(state, company_size=number)
            state["last_interpreter"] = "count clarification"
            return [f"Thanks, I've updated the company size to {number} employees. "
                    "What month or quarter are you aiming for?"]
        if re.fullmatch(r"months?[.!]?", text, re.I):
            update_lead_profile(state, timeline=f"in {number} months")
            state["last_interpreter"] = "timing clarification"
            return []
    if state.get("external_users_for") and re.search(
            r"\b(?:no|without|no longer (?:using|including)|don't include) (?:contractors|external users|partners)\b",
            text, re.I):
        state.pop("external_users_for", None)
    conflict = count_conflict(state)
    if conflict:
        if _external_scope(text, *conflict):
            state["external_users_for"] = count_pair(state)
            state["last_interpreter"] = "count clarification"
            return []
        if (is_affirmation(text) or re.fullmatch(r"(?:no|review|booking link|score|\d+)[.!]?", text, re.I)
                or re.fullmatch(r"(?:no|\d+) (?:contractors|external users|partners)[.!]?", text, re.I)):
            return []
    pending = state.get("clarification", {})
    if pending.get("field") == "timeline":
        choice = re.fullmatch(r"(?:the )?(first|second|former|latter|earlier|later|1|2)(?: one| option| end)?[.!]?", text, re.I)
        for option in pending["options"]:
            if re.fullmatch(r"(?:q[1-4]|[A-Za-z]+)(?: of)? 20\d\d", option, re.I) and (
                    text.strip(" .!").casefold() == option.split()[0].casefold()):
                update_lead_profile(state, timeline=option)
                state["last_interpreter"] = "timing clarification"
                return []
        if choice:
            index = 0 if choice[1].lower() in ("first", "former", "earlier", "1") else 1
            update_lead_profile(state, timeline=pending["options"][index])
            state["last_interpreter"] = "timing clarification"
            return []
        if is_affirmation(text):
            return []  # "yes" cannot choose between two months.
    if state.get("asked_field") == "timeline" and re.fullmatch(r"[1-9]\d{0,2}", text):
        state["number_pending"] = text
        state["last_interpreter"] = "unit clarification"
        return [f"Does {text} mean employees, or is that a timeframe? "
                "You can say 'employees', 'months', or give a target date."]
    if state.get("live_demo") and not mentions:
        live = live_timing.timing_turn(state, text, call_ollama, is_affirmation(text))
        if live is not None:
            return live
    elif mentions:
        state.pop("rollout_proposal", None)
    # Simple commands, product names and acknowledgments don't need inference.
    if is_affirmation(text) and state.get("asked_field") == "use_case":
        state["last_interpreter"] = "incomplete review"
        return []
    if re.fullmatch(r"(?:(?:can|could|may) (?:we|i) |(?:i|we) (?:want|need) to )?"
                    r"(?:book|schedule|get) (?:a |the )?(?:demo|meeting)(?: (?:right )?now)?[.!?]*", text, re.I):
        state["last_interpreter"] = "booking check"
        return ["I'll need a complete, confirmed review before I can check demo eligibility."]
    if (state.get("auto") or state.get("guided") or state.get("lean") or state.get("interview") or state.get("live_demo") or acknowledgement(text)
            or SELECTION.fullmatch(text) or len(mentions) > 1):
        # A failed local attempt must not contaminate the model's interpretation.
        local = deepcopy(state)
        answer = local_turn(local, text, mentions)
        new_goal = local.get("lead_profile", {}).get("use_case")
        uncertain = ((state.get("auto") or state.get("guided")) and new_goal and new_goal != state.get("lead_profile", {}).get("use_case")
                     and not GOAL_EVIDENCE.search(new_goal))
        if uncertain:
            answer = None
        if (answer is None and ready_for_review(state) and not topic_request(text)
                and re.search(r"\b(?:confirm\w*|unconfirmed|yes|no|wait|looks good|i think so)\b", text, re.I)):
            state["last_interpreter"] = "review clarification"
            state["_hold_review"] = True
            return ["I haven't confirmed anything. Tell me what to change, "
                    "or say 'review' to check the details again."]
        # Guided mode consults Llama for open business needs, even when Python knows
        # some keywords. Auto voice uses the same bounded call only for unresolved turns.
        bounded = (state.get("guided") or (state.get("auto") and state.get("voice_trial")))
        goal = False
        if bounded and not state.get("interview") and not state.get("live_demo"):
            goal = (state.get("guided") and not mentions and guided.open_goal(state, text)
                    and new_goal and not answer and not local.get("partial_goal"))
            if answer is None or goal:
                short = guided.interpret(call_ollama, state, text,
                                         local_goal=new_goal if goal and not uncertain else None)
                if short is not None:
                    if ready_for_review(state) and not topic_request(text):
                        state["_hold_review"] = True
                    return short
                state["last_interpreter"] += " | Python recovery"
                if answer is None:
                    if ready_for_review(state):
                        state["_hold_review"] = True
                        return ["I haven't confirmed anything. Which detail should we revisit? "
                                "Say 'review' to see the current details again."]
                    if is_question(text) and state.get("product_context"):
                        return ["I can't verify that from the product details I have. "
                                "Would it help to go over features, setup or pricing?"]
                    if state.get("asked_field") == "use_case":
                        return ["I may have missed your meaning. What would you like the product to help you do?"]
                    return []
                local["last_interpreter"] = state["last_interpreter"]
                local["_llama_used"] = True
                if "last_usage" in state:
                    local["last_usage"] = state["last_usage"]
        if answer is not None:
            state.clear()
            state.update(local)
            if not goal:
                state["last_interpreter"] = "local shortcut"
            return answer
        if state.get("interview") or state.get("live_demo"):
            state["last_interpreter"] = "offline clarification"
            if not state.get("product_context") or state.get("asked_field"):
                return []
            return ["I couldn't verify that change. Please name the detail and its new value, "
                    "or say 'review' to check the previous details."]
    try:
        schema = LEAN_SCHEMA if state.get("lean") else TURN_SCHEMA
        data = call_ollama(messages_for(conversation, state, text), schema=schema)
        if isinstance(data, dict):
            state["last_usage"] = {k: data[k] for k in ("prompt_eval_count", "eval_count", "total_duration")
                                   if type(data.get(k)) is int}
        msg = data.get("message") if isinstance(data, dict) and not data.get("error") else None
        if not isinstance(msg, dict) or msg.get("role", "assistant") != "assistant":
            raise ValueError("Invalid assistant message")
        if not msg.get("tool_calls"):
            if not isinstance(msg.get("content"), str):
                raise ValueError("Missing interpretation")
            result = decode(msg["content"])
    except (OSError, http.client.HTTPException, ValueError) as error:
        fallback = None if state.get("auto") and uncertain else local_turn(state, text, mentions)
        if state.get("auto") and fallback is None and state.get("asked_field"):
            fallback = []
        if fallback is None and _timing_fragment(state, text):
            fallback = []
        if fallback is None:
            raise
        reason = "invalid model response" if isinstance(error, ValueError) else "model unavailable"
        state["last_interpreter"] = f"local fallback ({reason})"
        return fallback
    if msg.get("tool_calls"):
        state["last_interpreter"] = "Ollama tool calls"
        if PRICE_ONLY.fullmatch(text) or overview_request(text):
            return local_turn(state, text, mentions) or []
        return _plan(conversation, state, text, verbose, data)
    state["last_interpreter"] = "Ollama structured interpretation"
    draft = result.pop("say", None)
    answers = apply_turn(state, text, result)
    if answers is None:
        state["last_interpreter"] = "local fallback (unclear interpretation)"
        answers = None if state.get("auto") and uncertain else local_turn(state, text, mentions)
    if answers is None:
        if _timing_fragment(state, text) or (
                state.get("asked_field") in ("company_size", "budget_signal") and not is_question(text)):
            return []
        return ["I'm not sure how to read that. Could you say a little more?"]
    if (isinstance(draft, str) and draft and not state.get("lean")
            and result["intent"] in ("discovery", "question", "overview")
            and (len(conversation) < 2 or draft not in conversation[-2].get("content", ""))):
        state["_draft"] = draft
        state["last_wording"] = "Python fallback"
    return answers


def run_agent_turn(conversation: list, session_state: dict, verbose: bool = False) -> str:
    text = conversation[-1]["content"].strip()
    state = session_state
    state["last_wording"] = "Python"
    state.pop("live_trace", None)
    state.pop("last_usage", None)
    state["user_turns"] = sum(m.get("role") == "user" and bool(m.get("content", "").strip())
                              for m in conversation)
    if is_affirmation(text) and confirm(state):
        answer = _outcome(state)
    elif confirmed(state) and re.fullmatch(r"(?:show |repeat )?(?:booking link|score|results)[.!?]?",
                                          text, re.I):
        answer = _outcome(state)
    else:
        # A non-confirmation may be a correction, even if extraction or the network fails.
        prior_review = state.get("pending_review")
        invalidate(state)
        if (is_affirmation(text) or text.lower() == "review") and ready_for_review(state):
            answer = _review_or_question(state)
        else:
            staged = deepcopy(state)
            active = state.get("product_context")
            overview = overview_request(text)
            if overview in PRODUCTS and (active == overview or (active == BOTH and is_question(text))):
                staged["_repeat_intro"] = overview
            staged["_product_answer"] = product_followup(staged, text)
            mentions = [] if staged["_product_answer"] else product_mentions(text, active)
            if len(mentions) == 1:
                if active == BOTH and mentions[0] != BOTH and DISCUSSION.match(text):
                    staged["discussion_product"] = mentions[0]
                elif (active == BOTH and mentions[0] != BOTH and (is_question(text) or topic_request(text))
                        and not re.search(r"\b(?:only|switch|instead|just|focus on)\b", text, re.I)):
                    staged["question_product"] = mentions[0]
                else:
                    staged.pop("discussion_product", None)
                    identify_product_context(staged, mentions[0])
            elif len(mentions) > 1:
                staged.pop("product_context", None)
                staged.pop("discussion_product", None)
                staged.pop("partial_goal", None)
                staged.pop("goal_hint", None)
            try:
                answers = _understand(conversation, staged, text, mentions, verbose)
            except TimeoutError:
                answer = "The local model timed out. Please retry. No changes were saved."
            except (OSError, http.client.HTTPException):
                answer = NETWORK_FAILURE
            except ValueError:
                answer = FAILURE
            else:
                staged.pop("_repeat_intro", None)
                staged.pop("question_product", None)
                if staged.get("last_interpreter") != "product follow-up":
                    staged["recent_topics"] = topic_request(text) if answers else []
                    if topic := staged.pop("_guided_topic", None):
                        staged["recent_topics"] = [topic]
                if staged.get("lead_profile", {}).get("use_case"):
                    staged.pop("goal_hint", None)
                if staged.pop("_hold_review", False):
                    answer = "\n\n".join(answers)
                else:
                    answer = _reply(state, staged, answers, text, prior_review)
                staged.pop("_goal_intent", None)
                state.clear()
                state.update(staged)
    state.pop("_llama_used", None)
    conversation.append({"role": "assistant", "content": answer})
    return answer


def new_conversation():
    return [{"role": "system", "content": build_system_prompt()}], {}
