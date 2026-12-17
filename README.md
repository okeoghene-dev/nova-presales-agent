# Nova · AI presales qualification agent

**Nova is a self-hosted AI agent that helps software buyers explore product fit and decide whether a technical demo would be useful.** It answers product questions, asks what the buyer wants to achieve and explains how relevant features could help.

## Why I built Nova

A demo request often says which product a buyer wants to see but leaves out the problem they need to solve. I built Nova to bring that discovery conversation forward, so buyers can get answers sooner and presales engineers can plan a demo around a specific business need.

For example, a sales manager asks about dashboards because the team generates plenty of leads but closes few deals. Nova can suggest comparing conversion rates at each sales stage. The presales engineer now has a specific workflow to demonstrate and can check whether the buyer’s CRM captures the data it requires.

Nova asks the buyer to review their goals, company size, timeline and budget status. Once they confirm, Python applies qualification rules and matches eligible buyers to a specialist from a local roster. If a booking link is configured, buyers can choose a time themselves.

The current MVP runs in a terminal using two sample products. The longer-term goal is a website integration where a company can supply its own approved product information.

**Okeoghene Esosuakpo** · Personal portfolio project · Python · Ollama · Llama 3.1 8B

## Explore Nova

| Path | What to expect | Where to start |
|---|---|---|
| A · Guided MVP | Interactive discovery with local inference and Python business rules | [Guided mode](#a-guided-mvp) |
| B · Discovery proof of concept | A controlled experiment with more freedom to phrase a buyer's problem | [Actual paired replies](DISCOVERY_AB.md) |
| Offline walkthrough | Try the decision rules without installing a model | [Three-minute demo](INTERVIEW.md) |

## Try it in three minutes

Use Python 3.10 or later from the repository root. The release was checked with Python 3.13 on Windows. The text console and offline tests use the standard library. No API key, model or microphone is needed for either command.

```bash
python -B demo.py
python -B main.py --interview
```

The first command runs a scripted example with simulated model responses. The second opens an interactive, rules-only console with booking links disabled. Try these messages one at a time.

```text
Analytics
We want to see how many leads turn into sales.
100 employees, 10 sales users
next month
I would like to see the pricing first.
no budget now
confirm
Actually, we're only 5 employees now.
confirm
includes contractors
confirm
```

Look for a $890 monthly estimate for ten seats, a 4/6 score and a local match. Once you correct the headcount, repeating “confirm” alone cannot restore the match. Explaining the contractors and confirming the revised review produces a 2/6 score. Type `debug` to see status, `restart` for a new session or `quit` to exit.

## A. Guided MVP

Use an existing Ollama installation with `llama3.1:8b` available locally. Check with `ollama list` and start the local service if needed. Nova expects the chat endpoint on loopback port 11434. It does not install a model.

```bash
python -B main.py --guided
```

Llama can classify a goal or complete a discovery question. Python handles common statements directly, checks proposed wording and owns every business decision. The trace shows when local logic answers or takes over after a timeout. The [architecture](ARCHITECTURE.md) explains the seven tools, session memory, pricing and review checks.

## B. Discovery proof of concept

Can a longer model-generated question uncover a buyer's actual goal? B reuses A's decision rules in a [comparison harness](compare_discovery.py). It accepts a fixed synthetic test set and does not have a separate interactive client. Run B alone or both arms on the same local model.

```bash
python -B compare_discovery.py --local --arm B
python -B compare_discovery.py --local --arm both
```

**Buyer** “Everyone is busy but some branches turn far fewer enquiries into orders than others.”

**A · 3.00 s** “I may have missed your meaning. What would you like the product to help you do?”

**B · 7.86 s** “Are you looking for a way to identify the specific branches that are underperforming in converting enquiries to orders?”

In one CPU trial across 15 paired discovery prompts, median time to a displayed answer was 3.004 seconds for A and 6.085 seconds for B. A used eight timeout fallbacks. Of 13 freer questions attempted in B, six were displayed and seven rejected. In another case B suggested a manual process the buyer had never described.

Each arm passed 15 separate policy probes. The timing includes fallback and excludes warm-up. The runs used different timeouts and generation limits. [See the method, limitations and complete paired results](DISCOVERY_AB.md).

I kept A as the demo because it responded sooner. B shows where a more specific question can help and where it can steer discovery in the wrong direction.

## Verification and scope

```bash
python -B -m unittest -q
python -B evaluate_dialogue.py
```

[Release validation](VALIDATION.md) · [Optional voice setup and privacy](SPEECH.md) · [Configuration names](.env.example)

- The two Loomstack products, their capabilities, prices and specialist roster are illustrative. No live CRM or calendar is connected. Escalation sets a session flag and notifies nobody.
- Leave `NOVA_BOOKING_URL` unset for demonstrations. An eligible buyer can receive a shared event link only if explicitly configured. An offer never establishes that a meeting took place.
- Use synthetic inputs. Conversation state lives in memory and terminal output can include buyer details. Voice is optional. ElevenLabs paths can send audio or text externally and incur charges.
- This is a portfolio MVP. Customer impact, production reliability and end-to-end voice performance have not been established.
