"""No real network, microphone, credentials or model calls."""
from datetime import date
import io
import wave
from unittest import TestCase
from unittest.mock import Mock, patch

import agent
import local_voice
import scribe_trial as trial
import speech_compare as bench
from test_speech_compare import PCM
from test_nova import turn


class ScribeTrialTests(TestCase):
    def setUp(self):
        for p in (patch("scribe_trial._credential", return_value=("placeholder", "test")),
                  patch("sys.stdout",io.StringIO())):
            p.start()
            self.addCleanup(p.stop)

    def test_identical_audio_with_three_per_clip_approvals(self):
        cloud = Mock(side_effect=bench.PROMPTS)
        tiny = Mock(side_effect=bench.PROMPTS)
        with patch("scribe_trial.start_trial", return_value=cloud), patch.object(bench,"load_tiny",return_value=tiny), \
                patch("windows_input.capture", return_value=PCM) as mic, \
                patch("local_voice.windows_speech", return_value={"heard":"wrong"}) as win, \
                patch("builtins.input", side_effect=["", "SEND"] * 3):
            self.assertEqual(bench.compare(device=0, elevenlabs=True),0)
        self.assertEqual(mic.call_count,3)
        self.assertEqual(cloud.call_count,3)
        for i, call in enumerate(cloud.call_args_list):
            self.assertIs(call.args[0],tiny.call_args_list[i].args[0])
            self.assertIs(call.args[0],win.call_args_list[i].kwargs["clip"])

    def test_no_remote_or_credentials_in_default_comparison(self):
        with patch("windows_input.capture",return_value=PCM), patch("local_voice.windows_speech",return_value={}), \
                patch.object(bench,"load_tiny",return_value=lambda c:""), patch("builtins.input",return_value=""), \
                patch("scribe_trial.start_trial") as setup:
            bench.compare()
        setup.assert_not_called()

    def test_disabled_on_skip_and_stop(self):
        cloud = Mock()
        with patch("scribe_trial.start_trial",return_value=cloud), patch("windows_input.capture",return_value=PCM), \
                patch("local_voice.windows_speech",return_value={}), patch.object(bench,"load_tiny",return_value=lambda c:""), \
                patch("builtins.input",side_effect=["", "", "", "STOP", ""]):
            self.assertEqual(bench.compare(elevenlabs=True),1)
        cloud.assert_not_called()

    def test_block_nonfree_unverifiable_and_overage(self):
        plan = dict(tier="free", character_count=1, character_limit=200, max_credit_limit_extension=0)
        for change in ({"tier":"starter"}, {"max_credit_limit_extension":"unlimited"},
                       {"max_credit_limit_extension":1}, {"character_count":200},
                       {"character_limit":None}, {"allowed_to_extend_character_limit":True}):
            with patch("scribe_trial._request",return_value={**plan, **change}) as network, \
                    patch("builtins.input",return_value="FREE"), self.assertRaises(trial.TrialBlocked):
                trial.start_trial()
            self.assertEqual(network.call_count,1)
            self.assertEqual(network.call_args.args[1],"GET")

    def test_missing_read_scope_requires_manual_confirmation(self):
        with patch("scribe_trial._request",return_value=None) as request, patch("builtins.input",return_value=""):
            self.assertIsNone(trial.start_trial())
            self.assertEqual(request.call_count,1)

    def test_recheck_exhaustion_before_upload(self):
        plan = dict(tier="free", character_count=1, character_limit=200, max_credit_limit_extension=0)
        with patch("scribe_trial._request",side_effect=[plan,{**plan,"character_count":200}]) as network, \
                patch("builtins.input",return_value="FREE"):
            send = trial.start_trial()
            with self.assertRaises(trial.TrialBlocked):
                send(PCM)
            self.assertTrue(all(call.args[1]=="GET" for call in network.call_args_list))

    def test_wav_preserves_bytes_and_three_request_limit(self):
        with patch("scribe_trial._request",side_effect=[None]+[{"text":"Analytics"}]*3) as network, \
                patch("builtins.input",return_value="FREE"):
            send = trial.start_trial()
            for _ in range(3):
                self.assertEqual(send(PCM),"Analytics")
            with self.assertRaises(trial.TrialBlocked):
                send(PCM)
        self.assertEqual(network.call_count,4)
        args=network.call_args.args
        self.assertEqual(args[1:3],("POST","/v1/speech-to-text"))
        payload=args[3]
        with wave.open(io.BytesIO(payload[payload.index(b"RIFF"):])) as wav:
            self.assertEqual((wav.getframerate(),wav.getsampwidth(),wav.getnchannels()),(16000,2,1))
            self.assertEqual(wav.readframes(wav.getnframes()),PCM)

    def test_failure_stops_all_later_uploads(self):
        with patch("scribe_trial._request",side_effect=[None,trial.TrialBlocked("timeout")]) as network, \
                patch("builtins.input",return_value="FREE"):
            send=trial.start_trial()
            for _ in range(2):
                with self.assertRaises(trial.TrialBlocked):
                    send(PCM)
        self.assertEqual(network.call_count,2)

    def test_hard_audio_duration_limit(self):
        with patch("scribe_trial._request",return_value=None) as network, patch("builtins.input",return_value="FREE"):
            send=trial.start_trial()
            for clip in (b"",b"x",PCM*9):
                with self.assertRaises(trial.TrialBlocked):
                    send(clip)
            self.assertEqual(network.call_count,1)

    def test_api_details_never_propagate(self):
        with patch("scribe_trial.http.client.HTTPSConnection") as https:
            response = https.return_value.getresponse.return_value
            response.status=401
            response.read.return_value=b'{"detail":{"status":"missing_permissions","message":"private"}}'
            self.assertIsNone(trial._request("placeholder","GET","/v1/user/subscription"))
            with self.assertRaises(trial.TrialBlocked) as failure:
                trial._request("placeholder","POST","/v1/speech-to-text")
            self.assertNotIn("private",str(failure.exception))

    def test_cloud_flag_cannot_enable_voice_session(self):
        with patch("sys.argv",["local_voice.py","--elevenlabs"]),patch("sys.stderr",io.StringIO()), \
                self.assertRaises(SystemExit):
            local_voice.cli()

    def test_spoken_quarter_and_intended_users(self):
        chat,state=agent.new_conversation()
        state.update(auto=True,interview=True)
        with patch("timing.today",return_value=date(2026,12,16)):
            for text in ("Analytics.","Track lead conversions.","About 50 people, about 10 will be in the solution.",
                         "I mean quarter four, 2027."):
                turn(chat,state,text)
            self.assertEqual(state["timeline_label"],"October to December 2027")
            self.assertEqual(state["intended_users"],10)
            self.assertIn("$890",turn(chat,state,"Let me see pricing first."))
            self.assertIn("Intended users: 10",turn(chat,state,"No budget yet."))
            self.assertIn("2/6",turn(chat,state,"Confirm."))
