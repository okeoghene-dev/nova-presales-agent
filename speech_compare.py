"""Matched local speech trials with separate opt-in for remote microphone transcription."""
import base64
import ctypes as c
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter, process_time

import windows_input

PROMPTS = ("Workflow Engine", "Analytics", "Track lead conversions")
PRODUCT_HINT = "Workflow Engine, Analytics, Loomstack."


def memory_mib():
    """Current and peak working set of the Python host, excluding child processes."""
    if sys.platform != "win32":
        return None
    class Counters(c.Structure):
        _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                    ("current", c.c_size_t), ("rest", c.c_size_t * 6)]
    counters = Counters()
    counters.cb = c.sizeof(counters)
    if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(counters), counters.cb):
        return counters.current / 2**20, counters.peak / 2**20


def load_tiny():
    location = os.getenv("NOVA_WHISPER_DIR", "").strip()
    if not location:
        raise FileNotFoundError("Set NOVA_WHISPER_DIR to a local Tiny English model directory.")
    directory = Path(location)
    for filename in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"):
        if not (directory / filename).is_file():
            raise FileNotFoundError("Incomplete local Tiny English installation")
    started = perf_counter()
    before = memory_mib()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    print("Loading local Tiny English / CPU INT8 / two inference threads...", flush=True)
    import numpy as np
    from faster_whisper import WhisperModel
    model = WhisperModel(str(directory), device="cpu", compute_type="int8",
                         cpu_threads=2, num_workers=1, local_files_only=True)
    print(f"Whisper startup including imports: {perf_counter() - started:.2f} s")
    after = memory_mib()
    if before and after:
        print(f"Python working set increase after loading: {after[0]-before[0]:.0f} MiB")

    def transcribe(clip, *, product=False):
        audio = np.frombuffer(clip, dtype="<i2").astype(np.float32) / 32768
        segments, _ = model.transcribe(audio, language="en", beam_size=1, best_of=1, temperature=0,
                                       condition_on_previous_text=False, without_timestamps=True,
                                       hotwords=PRODUCT_HINT if product else None,
                                       vad_filter=False, max_new_tokens=64)
        return " ".join(s.text.strip() for s in segments).strip()
    return transcribe


def timed(fn, clip):
    start = perf_counter()
    text = fn(clip)
    return text, perf_counter() - start


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def compare(synthetic=False, device=None, *, synthetic_scribe=None, elevenlabs=False, hints=False):
    """Keep local, synthetic and explicitly approved microphone trials distinct."""
    if synthetic_scribe is not None and not synthetic:
        raise ValueError("Synthetic callback cannot process microphone samples")
    if elevenlabs and synthetic:
        raise ValueError("The live microphone option requires --compare")
    from local_voice import windows_speech
    from scribe_trial import start_trial, TrialBlocked
    remote = None
    if elevenlabs:
        try:
            remote = start_trial()
        except TrialBlocked as exc:
            print("Scribe disabled.", exc)
        except (OSError, ValueError):
            print("Scribe disabled. Could not read the voice configuration.")
    if synthetic:
        print("Synthetic samples only.")
    elif remote:
        print("Three-way microphone trial. Each upload needs SEND. No audio files or agent turns.")
    else:
        print("Microphone trial. Local only. No audio files or agent turns.")
    tiny = load_tiny()
    def windows(clip):
        return windows_speech("listen", clip=clip, product=False).get("heard", "")
    if hints:
        # Compare on the same samples. The third phrase is a negative control.
        engines = {"Tiny baseline": tiny, "Tiny with hint": lambda clip: tiny(clip, product=True)}
    else:
        engines = {"Windows": windows, "Tiny English": tiny}
    if synthetic_scribe is not None:
        engines["Scribe v2"] = synthetic_scribe
    if remote:
        engines["Scribe v2"] = remote
    stats = {k: [] for k in engines}
    failures = set()
    trials = 0
    for phrase in PROMPTS:
        print(f"\nReference: {phrase}", flush=True)
        if synthetic:
            sample = windows_speech("sample", phrase)
            pcm = base64.b64decode(sample["pcm"], validate=True)
        else:
            if input("Enter to start, or type quit to stop: ").strip():
                break
            pcm = windows_input.capture(device)
        clip, info = windows_input.prepare(pcm)
        del pcm
        if not clip:
            print(info["issue"])
            continue
        trials += 1
        print(f"Captured {info['duration']:.2f} s | {info['level']} dBFS", flush=True)
        for label, fn in engines.items():
            if label in failures:
                continue
            if fn is remote:
                approval = input("Type SEND to upload this same clip to ElevenLabs, Enter to skip, or STOP to disable Scribe: ").strip()
                if approval != "SEND":
                    if approval == "STOP":
                        failures.add(label)
                    print("Clip kept local.")
                    continue
            try:
                cpu = process_time()
                heard, elapsed = timed(fn, clip)
                cpu = process_time() - cpu
            except TrialBlocked as error:
                print("Scribe stopped.", error, "Continuing locally.")
                failures.add(label)
                continue
            except (OSError, ValueError, RuntimeError) as error:
                print(label, "unavailable:", type(error).__name__)
                failures.add(label)
                continue
            correct = words(heard) == words(phrase)
            stats[label].append((correct, elapsed))
            suffix = f" | CPU {cpu:.2f} s" if label == "Tiny English" else ""
            print(f"{label}: {heard or '(none)'} | {'match' if correct else 'different'} | {elapsed:.2f} s{suffix}", flush=True)
        del clip
    for name, scores in stats.items():
        if scores:
            print(f"{name}: {sum(ok for ok,_ in scores)}/{len(scores)} exact, median {median(t for _,t in scores):.2f} s")
    count = len(stats.get("Scribe v2", []))
    if elevenlabs:
        print(f"ElevenLabs transcripts received: {count}/{len(PROMPTS)}. This is not a credit balance.")
        if count != len(PROMPTS):
            print("Partial comparison. Only compare results for clips processed by all three.")
    usage = memory_mib()
    if usage:
        print(f"Python peak working set: {usage[1]:.0f} MiB (excludes PowerShell)")
    if not hints:
        print("Windows timings include helper startup.")
    print("Tiny loads once. Case and punctuation ignored.")
    return int(bool(failures) or trials != len(PROMPTS) or (elevenlabs and count != len(PROMPTS)))
