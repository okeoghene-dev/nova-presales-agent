"""Regression checks from two voice sessions. No microphone, speakers, credentials or model."""
from contextlib import redirect_stdout
from datetime import date
import io
import json
import wave
from unittest import TestCase
from unittest.mock import Mock, patch

import agent
import local_voice
import qualification
import scribe_trial
import tools


class VoiceReplays(TestCase):
    def setUp(self):
        for p in (patch("timing.today", return_value=date(2026, 12, 16)),
                  patch.object(agent, "call_ollama", side_effect=AssertionError("unexpected inference"))):
            p.start()
            self.addCleanup(p.stop)
        self.chat, self.state = agent.new_conversation()
        self.state.update(auto=True, voice_trial=True)

    def say(self, text):
        self.chat.append({"role": "user", "content": text})
        return agent.run_agent_turn(self.chat, self.state)

    def analytics(self):
        self.say("Talk to me about the analytics product.")
        self.assertEqual(self.state.get("asked_field"), "use_case")
        self.assertNotIn("use_case", self.state.get("lead_profile", {}))
        self.say("I want to track sales conversions")
        answer = self.say("We have about two hundred people, but twenty people will be using the solution")
        self.assertIn("200 employees", answer)
        self.assertEqual(self.state["intended_users"], 20)

    def test_workflow_no_budget_and_pricing_together(self):
        self.say("Tell me about Workflow Engine.")
        self.say("I would like to simplify our serum and internal tools.")
        self.say("Roughly 100 people, but 20 people will be using the solution.")
        self.assertIn("October to December 2027", self.say("We would like to start in Q4, 2027."))
        answer = self.say("If the target looks fine, no, we don't have a budget yet, but tell me about the pricing.")
        self.assertIn("$49", answer)
        self.assertIn("serum", answer)
        self.assertIn("3/6", self.say("Confirm."))

    def test_analytics_correction_preserves_scale_and_requires_fresh_review(self):
        self.analytics()
        answer = self.say("I am not sure yet, but let's say in two months time we are looking to implement")
        self.assertIn("February 2027", answer)
        self.assertIn("$1,780", self.say("We have not set a budget, but please can you show me the pricing?"))
        for correction in ("Can you change the budget to about $50 million?", "Change the budget to $50 million.",
                           "$50 million for the budget, not $50, $50 million"):
            self.assertIn("$50 million", self.say(correction))
            self.assertEqual(self.state["lead_profile"]["budget_signal"], "$50 million")
            self.assertNotIn("lead_score", self.state)
            self.assertIn("5/6", self.say("Confirm"))
            self.assertFalse(self.state.get("booking_offered"))

    def test_conflicting_amount_revokes_confirmation(self):
        self.analytics()
        self.say("next month")
        self.say("$50 million")
        self.say("confirm")
        self.assertTrue(qualification.confirmed(self.state))
        answer = self.say("Our budget is $50 or $50 million")
        self.assertIn("one budget", answer)
        self.assertNotIn("lead_score", self.state)
        self.assertFalse(qualification.ready_for_review(self.state))
        self.assertNotIn("budget_signal", self.state["lead_profile"])

    def test_matching_relative_and_absolute_dates(self):
        self.analytics()
        self.assertIn("February 2027", self.say("Two months time means in February 2027"))

    def test_scribe_replay_requires_a_real_goal(self):
        self.say("Talk to me about the analytics product.")
        self.say("We have about two hundred people, but twenty people will be using the solution")
        self.assertIn("start", self.say("About 200"))
        self.say("I am not sure yet, but let's say in two months time we are looking to implement")
        self.say("Two months time means in February 2027")
        self.say("February 2027")
        self.assertIn("$1,780", self.say("We have not set a budget, but please can you show me the pricing?"))
        self.say("Can you change the budget to about $50 million?")
        self.say("Change the budget to $50 million.")
        self.say("$50 million for the budget, not $50, $50 million")
        self.assertIn("decision", self.say("Confirm"))
        self.assertEqual(self.state["lead_profile"]["budget_signal"], "$50 million")
        self.assertEqual(qualification.missing_fields(self.state), ["use_case"])
        self.assertNotIn("lead_score", self.state)
        self.assertNotIn("assigned_pe", self.state)

    def test_contradictory_dates_need_clarification(self):
        self.analytics()
        self.assertIn("more than one", self.say("Two months time means in March 2027"))
        self.assertNotIn("timeline", self.state["lead_profile"])

    def test_currency_cannot_be_truncated_by_tool_or_reclassified(self):
        call = {"function": {"name": "update_lead_profile", "arguments": {"budget_signal": "$50"}}}
        agent.execute_tool_call(call, self.state, "Our budget is $50 million")
        self.assertNotIn("budget_signal", self.state.get("lead_profile", {}))
        tools.update_lead_profile(self.state, budget_signal="$50 million", budget_group="unfunded")
        self.assertEqual(self.state["lead_profile"]["budget_signal"], "$50 million")
        self.assertTrue(qualification.lacks_funding("$0 million"))


class SpeechOutput(TestCase):
    def setUp(self):
        redir = redirect_stdout(io.StringIO())
        redir.__enter__()
        self.addCleanup(redir.__exit__, None, None, None)

    def test_full_default_and_optional_brief(self):
        state = {"timeline_label": "April 2027"}
        answer = "Your start is April 2027.\n\nHave you set a budget?"
        with patch("local_voice.windows_speech") as speak:
            local_voice.LocalVoice().speak(state, answer)
            speak.assert_called_once_with("speak", answer)
            local_voice.LocalVoice(brief=True).speak(state, answer)
            self.assertIn("on screen", speak.call_args.args[1])

    def test_flash_full_review_in_memory_and_mute(self):
        output = Mock(return_value=b"\x01\x00" * 1600)
        sound = Mock(SND_MEMORY=4, SND_NODEFAULT=2)
        voice = local_voice.LocalVoice(output=output)
        answer = "Review your budget.\n\nDoes that look right?"
        with patch.dict("sys.modules", {"winsound": sound}), patch("local_voice.windows_speech") as windows:
            voice.speak({"pending_review": True}, answer)
            voice.muted = True
            voice.speak({}, "Ignored")
            windows.assert_not_called()
        output.assert_called_once_with(answer)
        sound.PlaySound.assert_called_once()
        with wave.open(io.BytesIO(sound.PlaySound.call_args.args[0])) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (16000, 1, 2))
            self.assertEqual(wav.readframes(1600), output.return_value)

    def test_provider_failure_never_retries(self):
        remote = Mock(side_effect=scribe_trial.TrialBlocked("Stopped"))
        voice = local_voice.LocalVoice(output=remote)
        with patch("local_voice.windows_speech") as windows:
            voice.speak({}, "Hello")
            voice.speak({}, "Second")
            windows.assert_not_called()
        self.assertTrue(voice.muted)
        self.assertIsNone(voice.output)
        remote.assert_called_once()

    @patch.dict("os.environ", {"ELEVENLABS_VOICE_ID": "test-voice"})
    def test_cancellation_and_caps(self):
        with patch("scribe_trial._authorize", return_value=("placeholder", False)), \
                patch("builtins.input", side_effect=["", "SPEAK", "SPEAK"]), \
                patch("scribe_trial.synthesize") as api:
            self.assertIsNone(scribe_trial.start_output())
            api.assert_not_called()
            for count, length in ((20, 1), (3, 2000)):
                _, output = scribe_trial.start_output()
                for _ in range(count):
                    output("a" * length)
                with self.assertRaises(scribe_trial.TrialBlocked):
                    output("b")
            self.assertEqual(api.call_count, 23)

    @patch.dict("os.environ", {"ELEVENLABS_VOICE_ID": "test-voice"})
    def test_flash_request_format_and_link_guard(self):
        with patch("scribe_trial.http.client.HTTPSConnection") as https:
            with self.assertRaises(scribe_trial.TrialBlocked):
                scribe_trial.synthesize("placeholder", "Visit https://example.com")
            https.assert_not_called()
            conn = https.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "audio/pcm"
            response.read.return_value = b"\x00" * 3200
            self.assertEqual(scribe_trial.synthesize("placeholder", "Hello"), response.read.return_value)
            self.assertIn("pcm_16000", conn.request.call_args.args[1])
            self.assertEqual(json.loads(conn.request.call_args.kwargs["body"]),
                             {"text": "Hello", "model_id": "eleven_flash_v2_5"})
            conn.close.assert_called_once()

    def test_combined_scribe_and_flash_are_independent(self):
        auth, output = ("placeholder", False), Mock()
        with patch("sys.argv", ["local_voice.py", "--elevenlabs", "--ollama", "--tts", "elevenlabs"]), \
                patch("scribe_trial.start_output", return_value=(auth, output)), \
                patch("scribe_trial.start_trial") as trial, patch("main.main") as console:
            self.assertEqual(local_voice.cli(), 0)
            trial.assert_called_once_with(conversation=True, authorization=auth)
            voice = console.call_args.kwargs["voice"]
            self.assertIs(voice.scribe, trial.return_value)
            self.assertIs(voice.output, output)
