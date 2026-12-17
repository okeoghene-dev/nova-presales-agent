"""Release checks with synthetic input only. These tests never need real credentials."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import compare_discovery as experiment
import guided
import scribe_trial
import speech_compare


class ReleaseTests(unittest.TestCase):
    def test_missing_key_cannot_search_for_files_or_contact_provider(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(Path, "read_text") as read, \
                patch.object(Path, "is_file") as probe, patch.object(scribe_trial, "_request") as network, \
                redirect_stdout(io.StringIO()), self.assertRaises(scribe_trial.TrialBlocked):
            scribe_trial.start_trial()
        probe.assert_not_called()
        read.assert_not_called()
        network.assert_not_called()

    def test_remote_output_needs_explicit_voice_before_authorization(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(scribe_trial, "_authorize") as authorize, \
                self.assertRaises(scribe_trial.TrialBlocked):
            scribe_trial.start_output()
        authorize.assert_not_called()

    def test_whisper_requires_explicit_model_directory(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(FileNotFoundError):
            speech_compare.load_tiny()

    def test_controls_in_both_arms_with_ollama_unavailable(self):
        for mode, handler in (("A", experiment.ORIGINAL), ("B", experiment.freer)):
            with self.subTest(mode=mode), patch("agent.call_ollama", side_effect=ConnectionRefusedError), \
                    patch.object(guided, "interpret", handler), redirect_stdout(io.StringIO()) as capture:
                experiment.controls(mode)
                self.assertEqual(capture.getvalue().count(f"{mode} policy "), len(experiment.POLICY))

    def test_policy_failure_stops_the_runner(self):
        with patch.object(experiment, "POLICY", [("review", "confirm")]), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "failed 1 policy"):
            # Case one expects the prospect to be ineligible. A confirmed review violates that expectation.
            experiment.controls("negative-control")
