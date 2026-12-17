"""Contract tests with in-memory placeholders, no microphone, SDK or network."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import agent
import main_voice
from test_nova import DETAILS, LINK, batch, call, final


class VoiceTests(unittest.TestCase):
    def test_first_turn_draft_is_screen_only(self):
        state = {"product_context": "loomstack_workflow", "lead_profile": {
            **DETAILS, "company_size": "51-200", "timeline": "this_quarter"}}
        self.assertNotIn("private", main_voice.spoken_reply(state, "private draft"))

    def test_cancel_before_import_or_charge(self):
        with patch("builtins.input", return_value=""), patch("main_voice.create_client") as client, \
                redirect_stdout(io.StringIO()):
            main_voice.main()
            client.assert_not_called()

    def test_same_core_and_private_summary(self):
        client = Mock()
        stt = client.speech_to_text.convert
        tts = client.text_to_speech.convert
        stt.side_effect = [Mock(text=s) for s in ["Workflow", ", ".join(DETAILS.values()), "Confirm."]]
        tts.return_value = [b"placeholder"]
        record, play, out = Mock(return_value=b"placeholder"), Mock(), io.StringIO()
        with patch("builtins.input", side_effect=["", "", "", "quit"]), \
                patch("tools.CALENDLY_LINK", LINK), redirect_stdout(out), \
                patch.object(agent, "call_ollama", side_effect=[
                    batch(call("update_lead_profile", **DETAILS)), final("Fake Person")]):
            main_voice.voice_loop(client, "test-voice", record, play)
        self.assertIn("5/6 (hot)", out.getvalue())
        self.assertIn(LINK, out.getvalue())
        self.assertNotIn("Fake Person", out.getvalue())
        self.assertEqual(stt.call_count, 3)
        self.assertEqual(play.call_count, 4)
        self.assertEqual(stt.call_args.kwargs["model_id"], "scribe_v2")
        self.assertEqual(tts.call_args.kwargs["output_format"], "pcm_16000")
        for request in tts.call_args_list:
            self.assertNotIn(DETAILS["use_case"], request.kwargs["text"])
            self.assertNotIn(LINK, request.kwargs["text"])

    def test_remote_errors_redacted(self):
        client = Mock()
        client.speech_to_text.convert.side_effect = RuntimeError("sensitive diagnostic")
        client.text_to_speech.convert.side_effect = RuntimeError("sensitive diagnostic")
        out = io.StringIO()
        with patch("builtins.input", side_effect=["", "quit"]), redirect_stdout(out):
            main_voice.voice_loop(client, "test-voice", Mock(return_value=b""), Mock())
        self.assertIn("Transcription failed", out.getvalue())
        self.assertIn("Speech or playback failed", out.getvalue())
        self.assertNotIn("sensitive", out.getvalue())
