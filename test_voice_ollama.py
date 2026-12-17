"""Full voice routing with isolated synthetic inputs. No microphone or external services."""
from contextlib import redirect_stdout
import io
from unittest import TestCase
from unittest.mock import Mock, patch

import agent
import local_voice
import main
import scribe_trial
import speech_compare
from test_interpretation import model_turn
from test_nova import LINK
from test_speech_compare import PCM


class FullVoiceTests(TestCase):
    def setUp(self):
        self.out = io.StringIO()
        self.redirect = redirect_stdout(self.out)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)
        for p in (patch("windows_input.capture", return_value=PCM), patch("tools.CALENDLY_LINK",LINK)):
            p.start()
            self.addCleanup(p.stop)

    def test_hint_used_once_at_selection_and_reset_on_restart(self):
        tiny = Mock(side_effect=["Workflow Engine","Automate lead routing","Analytics"])
        voice = local_voice.LocalVoice(0, tiny)
        voice.muted = True
        with patch("builtins.input",side_effect=["","send","","send","restart","","send","quit"]), \
                patch.object(agent,"call_ollama",return_value=model_turn(use_case="Automate lead routing")) as model:
            main.main(voice=voice, mode="natural")
        self.assertEqual(model.call_count,1)
        self.assertEqual([call.kwargs["product"] for call in tiny.call_args_list],[True,False,True])
        self.assertIn("Ollama structured interpretation",self.out.getvalue())

    def test_baseline_preserved(self):
        tiny = Mock(return_value="Workflow Engine")
        voice = local_voice.LocalVoice(0,tiny,hints=False)
        with patch("builtins.input",side_effect=["","send"]):
            self.assertEqual(voice.read(),"Workflow Engine")
        tiny.assert_called_once()
        self.assertFalse(tiny.call_args.kwargs["product"])

    def test_hint_comparison_reuses_same_clips_with_no_external_requests(self):
        tiny=Mock(return_value="Analytics")
        with patch("speech_compare.load_tiny",return_value=tiny), patch("builtins.input",return_value=""), \
                patch("scribe_trial.start_trial") as trial, patch("local_voice.windows_speech") as windows:
            self.assertEqual(speech_compare.compare(hints=True),0)
        trial.assert_not_called()
        windows.assert_not_called()
        self.assertEqual(tiny.call_count,6)
        for pos in (0,2,4):
            first,second=tiny.call_args_list[pos:pos+2]
            self.assertIs(first.args[0],second.args[0])
            self.assertFalse(first.kwargs)
            self.assertTrue(second.kwargs["product"])

    def run_conversation(self, remote):
        replies=["Analytics","Track lead conversions","50","next month","no budget yet","confirm"]
        transcribe=Mock(side_effect=replies)
        voice = local_voice.LocalVoice(0, scribe=transcribe) if remote else local_voice.LocalVoice(0,transcribe)
        voice.muted=True
        actions=(["","SEND","send"] if remote else ["","send"])*len(replies)
        with patch("builtins.input",side_effect=actions+["debug","restart","debug","quit"]), \
                patch("agent.call_ollama",side_effect=[model_turn(use_case=replies[1]),
                      model_turn(company_size="50"),model_turn(timeline="next month"),
                      model_turn(budget_signal="no budget yet")]) as model:
            main.main(voice=voice,mode="natural")
        self.assertEqual(model.call_count,4)
        self.assertEqual(transcribe.call_count,6)
        text=self.out.getvalue()
        self.assertIn("3/6 (warm)",text)
        self.assertIn("Confirmed: True Matched: True Link offered: False",text)
        self.assertNotIn(LINK,text)
        self.assertIn("Confirmed: False",text)
        self.assertEqual(text.count("Mode: natural"),2)

    def test_full_tiny_conversation(self):
        self.run_conversation(False)

    def test_full_scribe_conversation(self):
        self.run_conversation(True)

    def test_cancel_upload_and_discard_transcript_are_separate(self):
        scribe=Mock(return_value="Confirm")
        voice=local_voice.LocalVoice(scribe=scribe)
        with patch("builtins.input",side_effect=["","","","SEND","","","SEND","change to 30 employees"]):
            self.assertEqual(voice.read(),"")
            scribe.assert_not_called()
            self.assertEqual(voice.read(),"")
            self.assertEqual(voice.read(),"change to 30 employees")
        self.assertEqual(scribe.call_count,2)

    def test_failed_upload_stops_capture_and_retains_keyboard(self):
        scribe=Mock(side_effect=scribe_trial.TrialBlocked("Stopped"))
        voice=local_voice.LocalVoice(scribe=scribe)
        with patch("builtins.input",side_effect=["","SEND","","Analytics"]), \
                patch("windows_input.capture",return_value=PCM) as capture:
            self.assertEqual(voice.read(),"")
            self.assertEqual(voice.read(),"")
            self.assertEqual(voice.read(),"Analytics")
        capture.assert_called_once()
        scribe.assert_called_once()

    def test_conversation_cap_is_separate_from_comparison(self):
        with patch("scribe_trial._credential",return_value=("placeholder","test")), \
                patch("scribe_trial._request",side_effect=[None]+[{"text":"ok"}]*15) as net, \
                patch("builtins.input",return_value="FREE"):
            send=scribe_trial.start_trial(conversation=True)
            for _ in range(15):
                self.assertEqual(send(PCM),"ok")
            with self.assertRaises(scribe_trial.TrialBlocked):
                send(PCM)
        self.assertEqual(net.call_count,16)

    def test_choose_one_recognizer_for_ollama(self):
        for args in (["--ollama"],["--ollama","--whisper","--elevenlabs"],["--ollama","--live-demo"]):
            with patch("sys.argv",["local_voice.py",*args]),patch("sys.stderr",io.StringIO()), \
                    self.assertRaises(SystemExit):
                local_voice.cli()

    def test_scribe_cli_defaults_to_auto_without_loading_whisper(self):
        with patch("sys.argv",["local_voice.py","--elevenlabs","--ollama"]), \
                patch("scribe_trial.start_trial",return_value=Mock()) as setup, \
                patch("speech_compare.load_tiny") as tiny, patch("main.main") as console:
            self.assertEqual(local_voice.cli(),0)
        tiny.assert_not_called()
        setup.assert_called_once_with(conversation=True)
        self.assertFalse(console.call_args.kwargs["interview"])
        self.assertFalse(console.call_args.kwargs["live_demo"])
        self.assertEqual(console.call_args.kwargs["mode"],"auto")

    def test_declined_remote_trial_never_starts_console(self):
        with patch("sys.argv",["local_voice.py","--ollama","auto","--elevenlabs"]), \
                patch("scribe_trial.start_trial",return_value=None),patch("main.main") as console:
            self.assertEqual(local_voice.cli(),0)
            console.assert_not_called()
