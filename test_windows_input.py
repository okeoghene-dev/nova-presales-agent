"""Audio and transcript controls. No test opens hardware or requires Windows."""
from array import array
from contextlib import redirect_stdout
import io
from unittest import TestCase
from unittest.mock import Mock, patch

import local_voice
import windows_input as audio


class CaptureTests(TestCase):
    def test_silence_and_short_clip_do_not_reach_recognition(self):
        for pcm in (bytes(32000), b"", b"\x10\x20" * 800):
            with patch("windows_input.capture", return_value=pcm), patch("local_voice.sys.platform", "win32"), \
                    patch.dict("os.environ", {"SystemRoot": "Windows"}), \
                    patch("local_voice.subprocess.run") as shell, redirect_stdout(io.StringIO()):
                self.assertEqual(local_voice.windows_speech("listen")["heard"], "")
                shell.assert_not_called()

    def test_quiet_gain_and_silence_padding(self):
        pcm = array("h", [200, -200] * 8000).tobytes()
        boosted, stats = audio.prepare(pcm)
        self.assertEqual(stats["duration"], 1)
        self.assertLess(stats["level"], -40)
        self.assertEqual(max(array("h", boosted)), 800)
        self.assertEqual(boosted[len(pcm):], bytes(audio.RATE))

    def test_high_amplitude_does_not_wrap_or_amplify(self):
        pcm = array("h", [-32768, 32767] * 8000).tobytes()
        out, stats = audio.prepare(pcm)
        self.assertEqual(stats["peak"], 32768)
        self.assertTrue(out.startswith(pcm))

    def test_driver_cleanup_on_error_and_stop(self):
        for status in (0, 1):
            api = Mock()
            for fn in ("waveInOpen", "waveInAddBuffer", "waveInPrepareHeader", "waveInGetID"):
                getattr(api, fn).return_value = 0
            api.waveInStart.return_value = status
            keyboard = Mock()
            keyboard.getwch.return_value = "\r"
            with patch("windows_input._winmm", return_value=api), \
                    patch("windows_input.inputs", return_value={0: "Test device"}), \
                    patch.dict("sys.modules", {"msvcrt": keyboard}), redirect_stdout(io.StringIO()):
                if status:
                    with self.assertRaises(RuntimeError):
                        audio.capture(0)
                else:
                    self.assertEqual(audio.capture(0), b"")
            api.waveInReset.assert_called_once()
            api.waveInUnprepareHeader.assert_called_once()
            api.waveInClose.assert_called_once()


class ChoiceTests(TestCase):
    def listen(self, report, selection, product=True):
        voice = local_voice.LocalVoice(device=3)
        voice.muted = True
        voice.speak({} if product else {"product_context": "both"}, "hello")
        with patch("builtins.input", side_effect=["", selection]), redirect_stdout(io.StringIO()), \
                patch("local_voice.windows_speech", return_value=report) as speech:
            result = voice.read()
        speech.assert_called_once_with("listen", product=product, device=3)
        return result

    def test_mismatch_requires_choice(self):
        report = {"heard": "walk from the engine", "product": "Workflow Engine"}
        self.assertEqual(self.listen(report, "pick"), "Workflow Engine")
        self.assertEqual(self.listen(report, "send"), "walk from the engine")
        self.assertEqual(self.listen(report, ""), "")
        self.assertEqual(self.listen(report, "Analytics"), "Analytics")

    def test_no_guess_sent_when_dictation_failed(self):
        report = {"heard": "", "product": "Analytics"}
        self.assertEqual(self.listen(report, "send"), "")
        self.assertEqual(self.listen(report, "pick"), "Analytics")

    def test_product_suggestions_off_during_discovery(self):
        report = {"heard": "next month", "product": "Analytics"}
        self.assertEqual(self.listen(report, "pick", product=False), "")
        self.assertEqual(self.listen(report, "send", product=False), "next month")

    def test_mic_test_cancels_without_capture_or_agent(self):
        with patch("builtins.input", return_value="quit"), patch("windows_input.inputs", return_value={0:"device"}), \
                patch("local_voice.windows_speech") as speech, patch("main.main") as agent, redirect_stdout(io.StringIO()):
            self.assertEqual(local_voice.mic_test(), 0)
            speech.assert_not_called()
            agent.assert_not_called()
