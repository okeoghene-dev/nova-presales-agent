"""Voice comparison and routing tests. No devices, model or network required."""
from array import array
from contextlib import redirect_stdout
import io
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import local_voice
import main
import speech_compare as bench

PCM = array("h", [16000, -16000] * 8000).tobytes()


class SpeechCompareTests(TestCase):
    def test_synthetic_scribe_cannot_receive_microphone_clips(self):
        cloud = Mock()
        with patch("windows_input.capture") as capture, self.assertRaises(ValueError):
            bench.compare(False, 0, synthetic_scribe=cloud)
        capture.assert_not_called()
        cloud.assert_not_called()

    def test_same_prepared_clip_reaches_both_local_engines(self):
        tiny = Mock(side_effect=bench.PROMPTS)
        with patch.object(bench, "load_tiny", return_value=tiny) as load, \
                patch("windows_input.capture", return_value=PCM) as capture, \
                patch("local_voice.windows_speech", side_effect=[{"heard":p} for p in bench.PROMPTS]) as win, \
                patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(bench.compare(False, 0), 0)
        load.assert_called_once()
        self.assertEqual(capture.call_count, 3)
        self.assertEqual(tiny.call_count, 3)
        for i, call in enumerate(win.call_args_list):
            self.assertEqual(call.args, ("listen",))
            self.assertFalse(call.kwargs["product"])
            self.assertIs(call.kwargs["clip"], tiny.call_args_list[i].args[0])
        self.assertEqual(out.getvalue().count("3/3 exact"), 2)

    def test_empty_capture_and_cancel_skip_transcription(self):
        tiny = Mock()
        with patch.object(bench, "load_tiny", return_value=tiny), patch("windows_input.capture", return_value=b""), \
                patch("builtins.input", side_effect=["", "quit"]), patch("local_voice.windows_speech") as win, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(bench.compare(False), 1)
        tiny.assert_not_called()
        win.assert_not_called()

    def test_only_case_and_punctuation_are_ignored(self):
        self.assertEqual(bench.words("Workflow ENGINE."), bench.words("workflow engine"))
        self.assertNotEqual(bench.words("Drag lead conversions"), bench.words("Track lead conversions"))
        self.assertNotEqual(bench.words("no budget"), bench.words("budget"))

    def test_missing_model_exits_before_import_or_download(self):
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
            bench.load_tiny()

    def test_transcript_edit_and_discard_even_with_whisper(self):
        voice = local_voice.LocalVoice(0, Mock(return_value="confirm"))
        with patch("windows_input.capture", return_value=PCM), patch("local_voice.windows_speech") as windows, \
                patch("builtins.input", side_effect=["", "", "", "no budget yet", "", "send"]), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(voice.read(), "")
            self.assertEqual(voice.read(), "no budget yet")
            self.assertEqual(voice.read(), "confirm")
        windows.assert_not_called()

    def test_windows_failure_does_not_skip_whisper_or_inflate_success(self):
        tiny = Mock(side_effect=bench.PROMPTS)
        with patch.object(bench, "load_tiny", return_value=tiny), patch("windows_input.capture", return_value=PCM), \
                patch("builtins.input", return_value=""), patch("local_voice.windows_speech", side_effect=RuntimeError()), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(bench.compare(False), 1)
        self.assertIn("Windows unavailable", out.getvalue())
        self.assertIn("Tiny English: 3/3", out.getvalue())

    def test_whisper_shares_review_and_confirmation_guard(self):
        tiny = Mock(side_effect=["Analytics.", "Track lead conversions.", "50", "next month", "No budget yet.", "confirm"])
        voice = local_voice.LocalVoice(0, tiny)
        voice.muted = True
        with patch("builtins.input", side_effect=["", "send"]*5 + ["debug", "", "send", "quit"]), \
                patch("windows_input.capture", return_value=PCM), patch("agent.call_ollama") as model, \
                patch("main_voice.create_client") as el, redirect_stdout(io.StringIO()) as out:
            main.main(interview=True, voice=voice)
        self.assertIn("Confirmed: False", out.getvalue())
        self.assertIn("3/6 (warm)", out.getvalue())
        model.assert_not_called()
        el.assert_not_called()
