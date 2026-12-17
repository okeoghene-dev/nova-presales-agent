"""Bounded opt-in ElevenLabs transcription and speech. No SDK or retries."""
import http.client
import io
import json
import os
import re
import secrets
import wave

from windows_input import RATE, SECONDS


class TrialBlocked(RuntimeError):
    """Only fixed messages may cross the API boundary."""


def _credential():
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if key:
        return key, "process environment"
    raise TrialBlocked("No configured ElevenLabs key. Do not paste credentials into this console.")


def _request(key, method, path, body=None, content_type=None):
    connection = http.client.HTTPSConnection("api.elevenlabs.io", timeout=20)
    try:
        headers = {"xi-api-key": key}
        if content_type:
            headers["Content-Type"] = content_type
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        data = json.loads(response.read(256 * 1024))
        if not isinstance(data, dict):
            raise TrialBlocked("Unexpected API response.")
        if response.status != 200:
            reason = data.get("detail")
            if (method == "GET" and response.status in (401, 403)
                    and isinstance(reason, dict) and reason.get("status") == "missing_permissions"):
                return None
            raise TrialBlocked(f"ElevenLabs returned HTTP {response.status}. No retry.")
        return data
    except (OSError, ValueError, http.client.HTTPException):
        raise TrialBlocked("ElevenLabs connection or response failed. No retry.") from None
    finally:
        connection.close()


def _verify_plan(key):
    data = _request(key, "GET", "/v1/user/subscription")
    if data is None:
        return False
    if data.get("tier") != "free":
        raise TrialBlocked("A free plan could not be established.")
    extension = data.get("max_credit_limit_extension", data.get("max_character_limit_extension"))
    if (type(extension) is not int or extension != 0
            or data.get("allowed_to_extend_character_limit") is True):
        raise TrialBlocked("Paid overages could not be ruled out.")
    used, limit = data.get("character_count"), data.get("character_limit")
    if type(used) is not int or type(limit) is not int or not 0 <= used < limit:
        raise TrialBlocked("No verified remaining included quota.")
    return True


def _multipart(clip):
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(RATE)
        audio.writeframes(clip)
    boundary = secrets.token_hex(18)
    body = bytearray()
    for name, value in (("model_id", "scribe_v2"), ("language_code", "eng"), ("tag_audio_events", "false")):
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="trial.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'.encode())
    body.extend(data.getvalue())
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    return bytes(body), "multipart/form-data; boundary=" + boundary


def _authorize(decline):
    key, label = _credential()
    print("Key source:", label)
    checked = _verify_plan(key)
    if not checked:
        print("Key lacks subscription-read permission. Nova cannot verify your plan or balance.")
    else:
        print("Free plan and unused quota reported. Prepaid balances still need checking.")
    print("Check this key's workspace at https://elevenlabs.io/app/subscription before continuing.")
    print("Proceed only on Free with free credits left, ZERO paid/prepaid balance, "
          "and automatic top-ups and paid overages off. Nova cannot enforce billing at the provider.")
    if input(f"Type FREE to confirm all conditions after checking, or Enter to {decline}: ").strip() != "FREE":
        return None
    return key, checked


def start_trial(*, conversation=False, authorization=None):
    remaining = 15 if conversation else 3
    print(f"Optional ElevenLabs Scribe v2. Up to {remaining} clips (8 seconds each plus 0.5 s padding).")
    print("Only approved microphone clips go to Scribe. ElevenLabs may retain audio and transcripts.")
    auth = authorization or _authorize("cancel" if conversation else "use local engines only")
    if not auth:
        return None
    key, checked = auth

    def transcribe(clip):
        nonlocal remaining
        if not remaining or not clip or len(clip) % 2 or len(clip) > (2 * SECONDS + 1) * RATE:
            raise TrialBlocked("Clip or request limit reached.")
        remaining -= 1
        if conversation:
            print(f"Session upload allowance after this attempt: {remaining}")
        try:
            if checked and not _verify_plan(key):
                raise TrialBlocked("Cannot recheck free quota.")
            body, content_type = _multipart(clip)
            result = _request(key, "POST", "/v1/speech-to-text", body, content_type)
            if not isinstance(result.get("text"), str):
                raise TrialBlocked("Missing transcript.")
            return " ".join(result["text"].split())
        except TrialBlocked:
            remaining = 0
            raise
    return transcribe


def synthesize(key, text):
    """Return a short PCM response in memory. Avoid exposing provider diagnostics."""
    voice = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", voice):
        raise TrialBlocked("Invalid configured voice identifier.")
    if not text.strip() or len(text) > 2500 or re.search(r"https?://", text, re.I):
        raise TrialBlocked("Speech length or link guard.")
    conn = http.client.HTTPSConnection("api.elevenlabs.io", timeout=30)
    try:
        conn.request("POST", f"/v1/text-to-speech/{voice}?output_format=pcm_16000",
                     body=json.dumps({"text": text, "model_id": "eleven_flash_v2_5"}),
                     headers={"xi-api-key": key, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise TrialBlocked(f"Speech synthesis returned HTTP {response.status}. No retry.")
        pcm = response.read(8_000_001)
        if (not response.getheader("Content-Type","").startswith(("audio/", "application/octet-stream"))
                or not 3200 <= len(pcm) <= 8_000_000 or len(pcm)%2):
            raise TrialBlocked("Invalid audio response.")
        return pcm
    except (OSError, ValueError, http.client.HTTPException):
        raise TrialBlocked("Speech synthesis failed. No retry.") from None
    finally:
        conn.close()


def start_output():
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", os.getenv("ELEVENLABS_VOICE_ID", "").strip()):
        raise TrialBlocked("Configure ELEVENLABS_VOICE_ID before enabling remote speech output.")
    print("ElevenLabs Flash will receive Nova's spoken replies, which may include the prospect's "
          "goal, headcount, timeline, budget, score and match. Use synthetic data only.")
    print("Maximum 20 replies and 6,000 characters for this session. Provider retention may apply.")
    authorization = _authorize("cancel")
    if not authorization or input("Type SPEAK to send reply text for this session or Enter to cancel: ").strip() != "SPEAK":
        return None
    key, checked = authorization
    requests, chars = 20, 6000

    def generate(text):
        nonlocal requests, chars
        if not requests or len(text) > chars:
            raise TrialBlocked("Speech session limit reached.")
        requests -= 1
        chars -= len(text)
        if checked and not _verify_plan(key):
            raise TrialBlocked("Could not verify free quota.")
        return synthesize(key, text)
    return authorization, generate
