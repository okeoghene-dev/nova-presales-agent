"""SoundCard capture and playback with in-memory WAV conversion."""

import io
import numpy as np
from scipy.signal import resample
import soundcard as sc
import soundfile as sf

TARGET_SAMPLE_RATE = 16000  # what we want to hand off to STT — standard for speech models
RECORD_SAMPLE_RATE = 48000  # record at the machine's native rate, resample down after


def record_until_enter() -> bytes:
    """
    Starts recording from the default microphone immediately using
    soundcard's WASAPI-direct recorder. Recording continues until the
    user presses Enter again. Returns WAV audio as raw bytes (mono,
    resampled to TARGET_SAMPLE_RATE), ready to hand to a transcribe()
    function.
    """
    mic = sc.default_microphone()
    print(f"Recording from: {mic.name} (press Enter to stop)")

    recorded_chunks = []
    chunk_size = 1024

    with mic.recorder(samplerate=RECORD_SAMPLE_RATE, channels=1) as recorder:
        import threading

        stop_flag = threading.Event()

        def wait_for_enter():
            try:
                input()
            finally:
                stop_flag.set()

        listener = threading.Thread(target=wait_for_enter, daemon=True)
        listener.start()

        while not stop_flag.is_set():
            chunk = recorder.record(numframes=chunk_size)
            recorded_chunks.append(chunk)
            if len(recorded_chunks) * chunk_size >= 60 * RECORD_SAMPLE_RATE:
                raise RuntimeError('Recording limit reached. Audio discarded.')

    if not recorded_chunks:
        raise RuntimeError("No audio was recorded — check your microphone.")

    audio_data = np.concatenate(recorded_chunks, axis=0)

    # soundcard returns shape (frames, channels) even for mono — flatten if needed
    if audio_data.ndim == 2:
        audio_data = audio_data.mean(axis=1)

    # Resample from the recording rate down to our target rate
    if RECORD_SAMPLE_RATE != TARGET_SAMPLE_RATE:
        num_target_samples = int(len(audio_data) * TARGET_SAMPLE_RATE / RECORD_SAMPLE_RATE)
        audio_data = resample(audio_data, num_target_samples)

    buffer = io.BytesIO()
    sf.write(buffer, audio_data, TARGET_SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def play_audio(audio_bytes: bytes, is_raw_pcm: bool = False, pcm_samplerate: int = 16000) -> None:
    """
    Plays audio through the default speakers using soundcard.

    Two cases:
    - is_raw_pcm=True: audio_bytes is headerless 16-bit PCM (this is what
      ElevenLabs' speak() returns, since we explicitly request pcm_16000
      output). Interpreted directly as int16 samples at pcm_samplerate.
    - is_raw_pcm=False (default): audio_bytes is a real, self-describing
      WAV file — decoded
      via soundfile, which reads the sample rate from the file header.
    """
    speaker = sc.default_speaker()

    if is_raw_pcm:
        data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        speaker.play(data, samplerate=pcm_samplerate)
    else:
        buffer = io.BytesIO(audio_bytes)
        data, samplerate = sf.read(buffer)
        speaker.play(data, samplerate=samplerate)