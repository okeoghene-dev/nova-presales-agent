"""Local voice by default. --elevenlabs sends approved clips. --tts elevenlabs sends replies."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import io
import wave

import main
import windows_input
from scribe_trial import TrialBlocked
from main_voice import spoken_reply


def windows_speech(action, text="", *, product=False, device=None, clip=None):
    """Pass data over stdin, never interpolate speech or user content into shell code."""
    if sys.platform != "win32" or action not in {"check", "listen", "speak", "sample"}:
        raise RuntimeError("Windows speech unavailable")
    exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    code = Path(__file__).with_name("windows_speech.ps1").read_text(encoding="utf-8")
    request = {"action": action, "text": text, "product": product}
    try:
        if action == "listen" and clip is not None:
            request["pcm"] = base64.b64encode(clip).decode("ascii")
        elif action == "listen":
            pcm, info = windows_input.prepare(windows_input.capture(device))
            print(f"Captured {info['duration']:.2f} s | loudest 100 ms: {info['level']} dBFS")
            if not pcm:
                print(info["issue"])
                return {"heard": ""}
            if info["level"] < -40:
                print("Quiet signal. Move closer or raise the microphone input level.")
            if info["peak"] >= 32760:
                print("Peak near the input limit. Try lowering the level if speech sounds distorted.")
            request["pcm"] = base64.b64encode(pcm).decode("ascii")
        proc = subprocess.run(
            [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", code],
            input=json.dumps(request).encode("ascii"),
            stdout=subprocess.PIPE, timeout=25 if action == "listen" else 180, check=True,
            env={k:v for k,v in os.environ.items() if not k.startswith("ELEVENLABS_")},
        )
        result = json.loads(proc.stdout.decode("utf-8-sig"))
        if isinstance(result, dict) and result.get("ok") is True:
            return result
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    raise RuntimeError("Local speech operation failed")


def play_pcm(pcm):
    import winsound
    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(pcm)
    winsound.PlaySound(wav.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)


class LocalVoice:
    def __init__(self, device=None, whisper=None, *, scribe=None, hints=True, output=None, brief=False):
        if whisper is not None and scribe is not None:
            raise ValueError("Choose one conversation recognizer")
        self.muted = False
        self.device = device
        self.product = True
        self.whisper = whisper
        self.scribe = scribe
        self.hints = hints
        self.blocked = False
        self.output = output
        self.brief = brief

    def speak(self, state, answer):
        self.product = not state.get("product_context")
        if self.muted:
            return
        text = spoken_reply(state, answer) if self.brief else answer
        try:
            if self.output is not None:
                from speech_compare import timed
                pcm, seconds = timed(self.output, text)
                print(f"[Voice] ElevenLabs Flash | {seconds:.2f} s to synthesize")
                play_pcm(pcm)
            else:
                windows_speech("speak", text)
        except TrialBlocked as error:
            print("ElevenLabs output stopped.", error, "Output muted. Type unmute for Windows playback.")
            self.output = None
            self.muted = True
        except (RuntimeError, OSError):
            print("Local playback unavailable. Continuing on screen. Type unmute to retry.")
            self.muted = True

    def read(self):
        typed = input("\nEnter to speak, or type a reply, mute, unmute or quit: ").strip()
        if typed.lower() in ("mute", "unmute"):
            self.muted = typed.lower() == "mute"
            print("Speech output muted." if self.muted else "Speech output enabled.")
            return ""
        if typed:
            return typed
        if self.blocked:
            print("Scribe stopped. Continue by typing or quit.")
            return ""
        print("Starting the microphone. Wait for Listening...", flush=True)
        try:
            if self.whisper is None and self.scribe is None:
                report = windows_speech("listen", product=self.product, device=self.device)
            else:
                clip, info = windows_input.prepare(windows_input.capture(self.device))
                if not clip:
                    print(info["issue"])
                    return ""
                from speech_compare import timed
                if self.scribe is not None:
                    if input(f"Type SEND to upload {info['duration']:.1f} s plus padding to ElevenLabs, "
                             "or Enter to discard: ").strip() != "SEND":
                        return ""
                    heard, elapsed = timed(self.scribe, clip)
                    print(f"ElevenLabs Scribe v2 | {elapsed:.2f} s")
                else:
                    hint = self.product and self.hints
                    heard, elapsed = timed(lambda audio: self.whisper(audio, product=hint), clip)
                    print(f"Tiny English | {'product hint' if hint else 'general'} | {elapsed:.2f} s")
                del clip
                report = {"heard": heard}
        except TrialBlocked as exc:
            self.blocked = True
            print("Scribe stopped.", exc, "Typed replies still work.")
            return ""
        except (RuntimeError, ValueError, OSError):
            print("Capture or transcription failed. Check your input device or type a reply.")
            return ""
        heard = report.get("heard", "").strip()
        suggestion = report.get("product", "").strip() if self.product else ""
        if not heard and not suggestion:
            print("No speech recognised. Nothing was submitted.")
            return ""
        if heard:
            print("Dictation:", heard)
        if suggestion.casefold() == heard.strip(" .!?").casefold():
            suggestion = ""
        if suggestion:
            print("Possible product:", suggestion, "(limited choices, may be wrong)")
        shortcuts = ("send for dictation, " if heard else "") + ("pick for product, " if suggestion else "")
        choice = input("Type " + shortcuts + "corrected text, or press Enter to discard: ").strip()
        if choice.lower() == "pick":
            return suggestion
        return heard if choice.lower() == "send" else choice


def check():
    print("Synthetic Windows speech check. No microphone or speakers used.", flush=True)
    try:
        report = windows_speech("check", product=True)
    except RuntimeError:
        print("Local speech check failed. Check Windows desktop speech and language settings. Text remains available.")
        return 1
    print("Voice:", report["voice"], "| Recognizer:", report["recognizer"])
    exact = 0
    names = 0
    for sample in report["results"]:
        print(f'{sample["expected"]} -> {sample["heard"] or "(no recognition)"} | product guess: {sample.get("product") or "(none)"}')
        if sample["expected"] in ("Analytics", "Workflow Engine", "Both"):
            names += sample["expected"].casefold() == sample.get("product", "").casefold()
        exact += sample["expected"].lower() == sample["heard"].strip(" .!?").lower()
    print(f"Exact dictation: {exact}/{len(report['results'])}. Product names: {names}/3.")
    print("The last two phrases are outside the product vocabulary. Discard any product guesses there.")
    return 0 if exact == len(report["results"]) and names == 3 else 2


def list_mics():
    try:
        devices = windows_input.inputs()
    except (OSError, RuntimeError):
        devices = {}
    if not devices:
        print("No Windows recording devices found. Check Sound > Input, or use text mode.")
        return {}
    for number, name in devices.items():
        print(f"  {number}  {name}")
    return devices


def mic_test(device=None):
    print("Local microphone test. No Nova session, model, speakers, files or external service.")
    devices = list_mics()
    if not devices or (device is not None and device not in devices):
        return 1
    print("Use only the sample phrases. Press Enter to stop each recording after speaking.")
    for phrase in ("Workflow Engine", "Analytics", "Track lead conversions"):
        start = input(f"\nSay '{phrase}'. Press Enter to start, or type quit to stop: ").strip()
        if start:
            break
        try:
            result = windows_speech("listen", product=phrase != "Track lead conversions", device=device)
        except RuntimeError:
            print("Capture or recognition failed. Check Sound > Input and run --check separately.")
            return 1
        print("Dictation:", result.get("heard") or "(none)")
        if "product" in result:
            print("Product guess:", result["product"] or "(none)")
    print("Nothing was sent to Nova.")
    return 0


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts", choices=["windows", "elevenlabs"], default="windows",
                        help="voice output, independent of the microphone recognizer")
    parser.add_argument("--brief", action="store_true", help="use shorter screen prompts for reviews and private details")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="synthetic loopback only")
    modes.add_argument("--compare", action="store_true", help="same microphone clips through Windows and Tiny English")
    parser.add_argument("--elevenlabs", action="store_true", help="opt in to Scribe v2 with --compare or --ollama")
    parser.add_argument("--hints", action="store_true", help="compare unhinted and hinted Tiny on each sample")
    parser.add_argument("--no-hints", action="store_true", help="turn off opening product hints in a Whisper session")
    modes.add_argument("--ollama", nargs="?", const="auto", choices=["natural","auto","guided","lean"],
                       help="default auto. Guided asks Llama for one short intent or follow-up. Natural can generate longer replies")
    modes.add_argument("--compare-synthetic", action="store_true", help="compare two local engines without a microphone")
    parser.add_argument("--whisper", action="store_true", help="use Tiny English for conversation")
    modes.add_argument("--list-mics", action="store_true", help="list devices without recording")
    modes.add_argument("--mic-test", action="store_true", help="three opt-in microphone trials without an agent")
    parser.add_argument("--mic", type=int, help="input number from --list-mics (otherwise Windows default)")
    modes.add_argument("--live-demo", action="store_true", help="use one local Llama timing check")
    args = parser.parse_args()
    if args.tts == "elevenlabs" and (args.compare or args.compare_synthetic or args.mic_test or args.check or args.list_mics):
        parser.error("ElevenLabs speech output is for conversations only.")
    if args.elevenlabs and not (args.compare or args.ollama):
        parser.error("--elevenlabs requires --compare or --ollama and a free-credit check")
    if args.ollama and args.elevenlabs == args.whisper:
        parser.error("Choose either --whisper or --elevenlabs for --ollama")
    if args.hints and not (args.compare or args.compare_synthetic):
        parser.error("--hints is only for a comparison")
    if args.no_hints and not args.whisper:
        parser.error("--no-hints requires --whisper")
    whisper = None
    if args.whisper and (args.check or args.mic_test or args.list_mics or args.compare or args.compare_synthetic):
        parser.error("--whisper selects a conversation engine. Use --compare separately.")
    if args.whisper or args.compare or args.compare_synthetic:
        import speech_compare
        try:
            if args.compare or args.compare_synthetic:
                return speech_compare.compare(args.compare_synthetic, args.mic, elevenlabs=args.elevenlabs,
                                              hints=args.hints)
            whisper = speech_compare.load_tiny()
        except (OSError, ImportError, ValueError, RuntimeError) as error:
            print("Speech test unavailable.", type(error).__name__, "See SPEECH.md or run the text console.")
            return 1
    if args.check:
        return check()
    if args.list_mics:
        return 0 if list_mics() else 1
    if args.mic_test:
        return mic_test(args.mic)
    if args.mic is not None and args.mic not in list_mics():
        parser.error("Choose a listed --mic number.")
    print("Nova voice | links disabled | use synthetic data only")
    scribe = None
    output = None
    if args.elevenlabs or args.tts == "elevenlabs":
        from scribe_trial import start_trial, start_output
        try:
            if args.tts == "elevenlabs":
                setup = start_output()
                if not setup:
                    print("ElevenLabs output cancelled.")
                    return 0
                authorization, output = setup
                if args.elevenlabs:
                    scribe = start_trial(conversation=True, authorization=authorization)
            elif args.elevenlabs:
                scribe = start_trial(conversation=True)
        except TrialBlocked as exc:
            print("ElevenLabs unavailable.", exc)
            return 1
        except (OSError, ValueError):
            print("Could not read the voice configuration.")
            return 1
        if args.elevenlabs and scribe is None:
            print("Scribe conversation cancelled.")
            return 0
    if scribe is not None:
        print("Scribe transcribes approved clips. Type SEND to upload, then review and type send to use the text.")
    else:
        print("Speech recognition is local.")
    print("Voice output:", args.tts, "|", "brief" if args.brief else "full replies",
          "| Enter opens the microphone. Type mute for text output only.")
    voice = LocalVoice(args.mic, whisper, scribe=scribe, hints=not args.no_hints, output=output, brief=args.brief)
    main.main(interview=not (args.live_demo or args.ollama), live_demo=args.live_demo,
              voice=voice, mode=args.ollama or "auto")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(cli())
    except (KeyboardInterrupt, EOFError):
        print("Session ended.")
