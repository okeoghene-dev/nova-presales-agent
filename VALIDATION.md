# Release validation

17 December 2026 · Windows · Python 3.13.15 · Synthetic inputs

## Current release candidate

| Check | Result |
|---|---|
| `python -B -m unittest -q` | 237 tests passed, including five release checks. |
| `python -B evaluate_dialogue.py` | 62 of 62 offline dialogue probes passed. No unauthorized outcomes detected. This matrix is also exercised by the unit suite. |
| `python -B demo.py` | Scores changed from 5/6 to 3/6 to 1/6 after corrections. The final request set a session flag and sent no notification. |
| `python -B main.py --interview` | Replayed the [README](README.md) sequence. The estimate was $890 per month, the score changed from 4/6 to 2/6 and confirmation stayed blocked while the counts conflicted. |
| A and B with stubbed model calls | Exercised 15 discovery statements per arm and passed all 15 policy probes per arm. These checks cover routing and policy. Stubs cannot assess naturalness or model speed. |

The five [release tests](test_release.py) cover missing credentials, missing speech configuration, missing model directory, both policy paths with the local service unavailable, and a negative control that checks the runner reports failure. The suite also includes tests for rejected wording, attempted early booking, stale confirmation and provider failures.

An additional local run used a Python audit hook to flag connection attempts, DNS lookups, datagram sends, subprocess launches and attempts to open a file named .env. The suite, scripted interview inputs and stubbed A/B checks triggered none of those events. This observation is limited to the monitored run and event types.

The [proposed CI workflow](.github/workflows/tests.yml) runs the unit suite, dialogue matrix and scripted demo. Local results are recorded here. Hosted CI has not run.

## Earlier live local model trial

The [A/B report](DISCOVERY_AB.md) preserves the earlier single CPU run with real Llama inference. It records 232 tests at that point. The additional five tests concern release behaviour. They do not change the historical latency measurements.

To repeat live inference, use a running Ollama service and an installed local Llama 3.1 8B model. These optional commands may take several minutes.

```bash
python -B compare_discovery.py --local --part goals
python -B compare_discovery.py --local --part controls
```

The release checks did not rerun live inference, install dependencies, open a microphone, call ElevenLabs, verify a calendar destination or exercise a real CRM. No results here establish production reliability or business impact.
