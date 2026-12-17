"""Optional push-to-talk console. External audio service, unverified on hardware."""

from agent import new_conversation, run_agent_turn
from elevenlabs_voice import create_client, speak, transcribe
from main import OPENING_MESSAGE, exit_requested
from qualification import ready_for_review


def spoken_reply(state, answer):
    # Keep personal discovery summaries and routing details on the console.
    if state.get("pending_review"):
        return "Please review the details on screen. Say confirm or tell me what to change."
    if state.get("profile_confirmed_by_user"):
        return "Your qualification result is on screen."
    if ready_for_review(state):
        return "Please check the message on screen."
    if state.get("clarification", {}).get("field") == "timeline":
        return "Could you clarify the target month? The options are on screen."
    if state.get("asked_field") == "user_scope":
        return "Please check the counts on screen. Are contractors or other external users included?"
    if state.get("last_interpreter") == "count clarification":
        return "Please check the updated details on screen."
    if "the Analytics estimate is" in answer:
        return "I've put the pricing and your estimate on screen."
    if "I've noted " in answer and "employees company-wide" in answer:
        return "I've noted both counts. Please check the details on screen."
    if "intended users" in answer and state.get("intended_users"):
        return "I have the number of users. How many employees are there across the company?"
    if state.get("timeline_label") and state["timeline_label"] in answer:
        return "Please check the target start on screen."
    if state.get("last_wording") in ("Llama follow-up", "Llama reflection"):
        # A generated opening can reflect the prospect's goal. Send only the checked question.
        return answer.rsplit("\n\n", 1)[-1].replace("! ", ". ").rsplit(". ", 1)[-1]
    return answer


def voice_loop(client, voice_id, record, play):
    history, state = new_conversation()

    def respond(answer):
        print("Nova:", answer)
        try:
            audio = speak(client, voice_id, spoken_reply(state, answer))
            play(audio, is_raw_pcm=True)
        except Exception:
            print("Speech or playback failed. The text response is above.")

    history.append({"role": "assistant", "content": OPENING_MESSAGE})
    respond(OPENING_MESSAGE)
    while True:
        if exit_requested(input("Enter to record, or type quit to exit: ")):
            break
        try:
            audio = record()
        except Exception:
            print("Recording failed. Check your device or run python main.py.")
            break
        try:
            text = transcribe(client, audio)
        except Exception:
            print("Transcription failed. Try again or type quit.")
            continue
        finally:
            del audio
        if not text:
            print("No speech detected.")
            continue
        if exit_requested(text):
            break
        history.append({"role": "user", "content": text})
        respond(run_agent_turn(history, state))


def main():
    print("Unverified voice demo. ElevenLabs receives microphone audio and spoken reply text.")
    print("Charges may apply. Use synthetic data. Press Enter again to stop recording.")
    if input("Type VOICE to proceed or press Enter to cancel: ").strip() != "VOICE":
        return
    try:
        from audio_io import record_until_enter, play_audio
        client, voice_id = create_client()
    except Exception:
        print("Check voice dependencies, key and voice ID. Text mode: python main.py")
        return
    voice_loop(client, voice_id, record_until_enter, play_audio)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("Session ended.")
