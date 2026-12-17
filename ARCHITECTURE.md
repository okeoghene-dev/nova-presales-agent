# How Nova handles one buyer conversation

[Guided MVP and demo](README.md) · [Experiment B](DISCOVERY_AB.md) · [Voice and privacy](SPEECH.md)

## A. Guided MVP

```mermaid
flowchart TD
    Buyer[Typed input or reviewed speech] --> CLI[Console and session]
    CLI --> Agent[Agent turn]
    Agent --> Rules[Local extraction and corrections]
    Agent -->|Optional local chat request| Llama[Llama 3.1 8B via Ollama]
    Llama --> Check[Validate label or wording]
    Check --> Plan[Python response selection]
    Rules --> Plan
    Plan --> Catalog[Illustrative product catalogue]
    Plan --> Profile[Reviewable session state]
    Profile -->|Exact review confirmed| Policy[Score and check eligibility]
    Policy -->|Warm or hot| Roster[Local specialist match]
    Roster -->|Eligible and configured| Link[Shared booking URL]
    Catalog --> Reply[Console reply]
    Profile --> Reply
    Policy --> Reply
    Roster --> Reply
    Link --> Reply
    Reply --> Buyer
```

[main.py](main.py) handles commands before routing a buyer message. [agent.py](agent.py) stages updates to a session dictionary. [discovery.py](discovery.py), [timing.py](timing.py) and [problem_memory.py](problem_memory.py) handle discovery fields, date ranges, supported goals and corrections. State is held in memory. Restarting creates a new session.

In guided mode, [guided.py](guided.py) can use one short request on a turn, either to classify an intent or to complete a discovery question. The text client sends the request to Ollama on 127.0.0.1 port 11434. [wording.py](wording.py) screens wording, and Python selects the next action. The socket read timeout for guided calls after warm-up is three seconds. A timeout can produce a fallback or a clarification. It is not a guarantee of total response time.

A buyer can approve a proposed use case without approving a qualification decision. The full review includes the product selection and supported profile details. The profile snapshot also tracks the timeline label, seats, explanation for external users and stored needs. A correction invalidates the previous decision. Some unrecognized replies also trigger a fresh review as a precaution.

## Seven application tools

[tools.py](tools.py) implements the tools. The guided path can call Python functions directly. The broader agent loop also supports model-proposed tool calls with validation.

| Tool | Responsibility |
|---|---|
| `identify_product_context` | Select Workflow Engine, Analytics or both. |
| `search_knowledge_base` | Read a topic from the selected static catalogue in [config.py](config.py). |
| `update_lead_profile` | Normalize discovery evidence and clear stale decisions. |
| `score_lead` | Require the current confirmed review before assigning a score. |
| `assign_presales_engineer` | Recheck qualification and select an available local specialist who covers the requested products. |
| `offer_demo_booking` | Recheck eligibility and roster match, then return a configured shared link if its format passes. |
| `escalate_to_human` | Record an explicit request in the session. No external notification is sent. |

## Business policy

[qualification.py](qualification.py) requires a product, use case, company size, timeline and funding disclosure. Intended users are optional. If disclosed users exceed headcount, the buyer must explain or correct that pair. The current review must match and at least three non-empty buyer messages must be present for confirmation.

| Signal | Points |
|---|---|
| Company size | 1–10 employees earn 0, 11–50 earn 1, 51 or more earn 2. |
| Use case | A completed, reviewable goal earns 1. |
| Timing | Immediate earns 2, next month or this quarter earns 1, other accepted categories earn 0. |
| Budget | A funding signal earns 1 unless classified as unfunded. A disclosed absence of funding earns 0. |

A score of 4–6 is hot, 2–3 is warm and below 2 is cold. Warm and hot profiles are eligible for a local match. This heuristic does not predict sales conversion. The roster uses fictional role labels. A URL format check cannot verify ownership, availability or a calendar event.

Analytics estimates use the intended seat count at the sample $89 monthly rate with a five-seat minimum. The simple estimate stops at the 100-seat Enterprise threshold. Company size is a separate scoring input.

## B. Discovery proof of concept

[compare_discovery.py](compare_discovery.py) substitutes an experimental interpretation function during its own synthetic sessions. On eligible statements the same local model can generate a short yes/no question. Python checks the format and screens for commitment language. Only the original buyer statement may become a tentative goal. The generated question cannot directly confirm, score or assign a profile.

The experiment allows a longer response and a 30-second wait. A plausible question can still introduce a wrong assumption. The [paired trial](DISCOVERY_AB.md) includes one such example involving proposal tracking. Both paths reuse the same policy module. The experiment is isolated from the interactive console.
