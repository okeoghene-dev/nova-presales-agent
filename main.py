"""Nova text console. No audio or external service credentials required."""

import argparse
from time import perf_counter
import tools
import agent
import live_timing
import guided

from agent import MODEL, new_conversation, run_agent_turn
from qualification import missing_fields

OPENING_MESSAGE = "Hi, I'm Nova. Would you like to explore Workflow Engine, Analytics or both?"


def exit_requested(text):
    return text.strip().lower().rstrip(".!? ").strip() in ("quit", "exit", "exits")


def main(interview=False, live_demo=False, voice=None, mode="auto"):
    def respond(answer):
        print("Nova:", answer)
        if voice:
            voice.speak(state, answer)

    if live_demo:
        print(f"Nova | live timing demo | {MODEL} | local rules elsewhere | links disabled")
        print("Warming up Ollama before the conversation...", flush=True)
        try:
            _, elapsed, _ = live_timing.classify(agent.call_ollama, "This month", warm=True)
        except live_timing.ERRORS:
            print("Warm-up failed. Check Ollama and the installed model, or use --interview offline.")
            return
        print(f"Ready in {elapsed:.2f} s. Give the goal and headcount first, then answer the timing question.")
        print("One live classification per conversation. Type restart for another.")
    elif interview:
        print("Nova | interview demo | offline rules | links disabled | restart for a new prospect")
        print("Try Analytics, describe a goal, ask about pricing and correct a detail after confirmation.")
    else:
        print(f"Nova | local Ollama | {MODEL} | auto, guided, natural or lean | debug for status | quit to exit")
        if mode == "guided":
            print("Warming up local Llama before speaking. No microphone or external requests.", flush=True)
            try:
                _, elapsed, _ = guided.warmup(agent.call_ollama)
                print(f"Ready in {elapsed:.2f} s. Llama interprets goals or phrases the next question. Python checks both.")
            except guided.ERRORS:
                print("Warm-up unavailable. Local recovery remains active. Llama may time out.")
    conversation, state = new_conversation()
    state.update(auto=mode == "auto", lean=mode == "lean", guided=mode == "guided", interview=interview,
                 live_demo=live_demo, voice_trial=voice is not None)
    if voice and not (interview or live_demo):
        print(f"Full conversation | {mode} | type auto, guided, lean or natural to switch | links disabled")
    conversation.append({"role": "assistant", "content": OPENING_MESSAGE})
    respond(OPENING_MESSAGE)
    while True:
        try:
            text = (voice.read() if voice else input("\nYou: ")).strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not text:
            continue
        if exit_requested(text):
            break
        if text.lower() == "restart":
            settings = {key: state.get(key, False) for key in ("auto", "guided", "lean", "interview", "live_demo", "voice_trial")}
            conversation, state = new_conversation()
            state.update(settings)
            conversation.append({"role":"assistant", "content":OPENING_MESSAGE})
            respond(OPENING_MESSAGE)
            continue
        if text.lower() in ("auto", "guided", "lean", "natural"):
            if interview or live_demo:
                print("Start main.py without a demo flag to change modes.")
                continue
            state["auto"] = text.lower() == "auto"
            state["guided"] = text.lower() == "guided"
            state["lean"] = text.lower() == "lean"
            print({"lean":"Lean mode. Local parsing first, Llama for interpretation when needed.",
                   "guided":"Guided mode. Llama interprets or phrases one follow-up. No warm-up on switch.",
                   "natural":"Natural mode. Llama can suggest conversational follow-ups.",
                   "auto":"Auto mode. Clear answers stay local. Ambiguous turns can use Llama."}[text.lower()])
            continue
        if text.lower() == "debug":
            print("Last discovery turn:", state.get("last_interpreter", "none"))
            print("Mode:", "live demo" if live_demo else "interview" if interview else "auto" if state.get("auto") else
                  "guided" if state.get("guided") else "lean" if state.get("lean") else "natural")
            print("Last reply wording:", state.get("last_wording", "Python"))
            usage = state.get("last_usage", {})
            if "total_duration" in usage:
                print("Ollama seconds:", round(usage["total_duration"] / 1e9, 2),
                      "Input tokens:", usage.get("prompt_eval_count", "?"),
                      "Output tokens:", usage.get("eval_count", "?"))
            print("Product selection:", state.get("product_context", "none"))
            print("Timing group:", state.get("lead_profile", {}).get("timeline", "unknown"))
            print("Missing fields:", ", ".join(missing_fields(state)) or "none")
            print("Confirmed:", bool(state.get("profile_confirmed_by_user")),
                  "Matched:", bool(state.get("assigned_pe")),
                  "Link offered:", bool(state.get("booking_offered")))
            continue
        conversation.append({"role": "user", "content": text})
        trace = (voice or state.get("guided")) and not (interview or live_demo)
        if trace:
            print("Processing locally...", flush=True)
            state.pop("last_interpreter", None)
        started = perf_counter()
        reply = run_agent_turn(conversation, state)
        if trace:
            print(f"[Agent] {state.get('last_interpreter', 'Python review or decision')} | "
                  f"{perf_counter() - started:.2f} s | wording: {state['last_wording']}")
        if state.get("live_trace"):
            print("[Live check]", state["live_trace"])
        respond(reply)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    demos = parser.add_mutually_exclusive_group()
    demos.add_argument("--interview", action="store_true", help="interactive offline demo with booking disabled")
    demos.add_argument("--live-demo", action="store_true", help="prewarm Llama and classify one timing reply live")
    demos.add_argument("--guided", action="store_true", help="warm Llama for intent checks and short discovery questions")
    args = parser.parse_args()
    if args.interview or args.live_demo:
        tools.CALENDLY_LINK = ""
    main(args.interview, args.live_demo, mode="guided" if args.guided else "auto")
