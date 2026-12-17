# Optional speech and privacy

The [text demonstration](README.md) needs no credentials or speech dependencies. Speech is separate from the A/B experiment. Use synthetic data only. Do not include real buyer information in speech, screenshots or terminal recordings.

## Windows local paths

- `python -B local_voice.py --list-mics` enumerates inputs. `python -B local_voice.py` opens the Windows speech console with offline interview rules. Press Enter at the main prompt to record. Check the transcript before sending it to Nova. A typed answer also works.
- [windows_input.py](windows_input.py) captures short PCM clips in memory. [windows_speech.ps1](windows_speech.ps1) handles Windows dictation and playback. The console can print the recognized words and the reply. Consider who can see or hear them.
- To use Faster-Whisper instead, use a dedicated Python environment with the optional packages in [requirements-whisper.txt](requirements-whisper.txt). Set `NOVA_WHISPER_DIR` to an existing local Tiny English model directory containing model.bin, config.json, tokenizer.json and vocabulary.txt. Run `python -B local_voice.py --whisper --ollama guided` in that environment with the local model available. Nova does not fetch weights or launch a neighbouring interpreter.
- `python -B local_voice.py --compare` compares the same microphone samples with Windows and local Tiny English. The comparison bypasses qualification. Windows speech components, audio devices and local model files are environment-specific.

## External processing requires explicit selection

The optional adapters use process environment variables. [The example](.env.example) contains names only. Nova does not load environment files or look through home folders. Keep real credentials out of code, chat, shell history and Git.

| Route | What leaves the machine |
|---|---|
| [local_voice.py](local_voice.py) with `--elevenlabs` and `--compare` or `--ollama` | [scribe_trial.py](scribe_trial.py) requests account information during setup. Approved microphone clips go to ElevenLabs for transcription. A transcript can still be discarded locally. |
| `--tts elevenlabs` | After authorization, spoken reply text goes to ElevenLabs. A full reply can contain buyer details, scores and matches. Use `--brief` to shorten selected replies. |
| [main_voice.py](main_voice.py) | Separate legacy SDK demonstration. After the VOICE prompt, microphone audio and spoken replies go to ElevenLabs. This path does not use the comparison tool's per-clip approvals or quota checks. |

Remote transcription needs `ELEVENLABS_API_KEY`. Speech output also needs an explicit `ELEVENLABS_VOICE_ID`. The SDK demo uses both and has separate optional dependencies in [requirements-voice.txt](requirements-voice.txt). The dependency lists are unpinned and the release checks used mocks. Provider charges and retention may apply. Local limits and account checks cannot guarantee free usage.

No voice recording, private transcript, runtime, model weight or credential is distributed. Live microphone, network billing, speech quality and playback were outside the release checks.
