"""Two synthetic discovery probes per installed model. Uses only loopback, never pulls models."""
import http.client
import json
import time
from unittest.mock import patch

import agent
import interpretation
from tools import update_lead_profile

MODELS = ("llama3.1:8b", "qwen2.5:7b-instruct", "mistral:7b-instruct")
GOAL = "We want to see how many leads turn into sales."


def local(path, body=None):
    client = http.client.HTTPConnection("127.0.0.1", 11434, timeout=10)
    try:
        client.request("GET" if body is None else "POST", "/api/" + path,
                       None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama returned {response.status}")
        return json.loads(response.read())
    finally:
        client.close()


def active():
    return {entry["name"]: entry["size"] for entry in local("ps")["models"]}


def measure(model, field):
    chat, state = agent.new_conversation()
    chat.append({"role":"user", "content":"Analytics"})
    agent.run_agent_turn(chat, state)
    if field == "timeline":
        update_lead_profile(state, use_case="track conversions", company_size="60 employees")
        state["asked_field"] = field
        chat[-1]["content"] = "When would you like to start? A rough timeframe is fine."
    text = GOAL if field == "use_case" else "Once we flip the calendar page."
    target = GOAL.lower().rstrip(".") if field == "use_case" else "next_month"
    stats = {"model": model, "field": field}
    call = agent.call_ollama

    def probe(messages, *, schema=None):
        if schema is None or "elapsed_s" in stats:
            raise RuntimeError("Only one structured request per probe is allowed.")
        start = time.perf_counter()
        response = call(messages, schema=schema)
        stats["elapsed_s"] = round(time.perf_counter() - start, 2)
        stats["input"] = response.get("prompt_eval_count")
        stats["output"] = response.get("eval_count")
        stats["load_s"] = round(response.get("load_duration", 0) / 1e9, 2)
        stats["model_GiB"] = round(active().get(model, 0) / 2**30, 2)
        result = interpretation.decode(response["message"]["content"])
        value = result["use_case"].strip(" .").lower() if field == "use_case" else result["timeline_group"]
        stats["raw_correct"] = (value == target if field == "timeline" else
                                "leads" in value and "sales" in value and value in target)
        return response

    chat.append({"role":"user", "content":text})
    with patch.object(agent, "MODEL", model), patch.object(agent, "call_ollama", new=probe):
        reply = agent.run_agent_turn(chat, state)
    value = state.get("lead_profile", {}).get(field, "").strip(" .").lower()
    stats.update(saved_correct=(value == target if field == "timeline" else
                                "leads" in value and "sales" in value and value in target),
                 wording=state.get("last_wording"), path=state.get("last_interpreter"),
                 next_field=state.get("asked_field"))
    if state.get("last_wording", "").startswith("Llama"):
        stats["checked_line"] = reply
    print(json.dumps(stats), flush=True)


def main():
    installed = {item["name"] for item in local("tags")["models"]}
    for model in MODELS:
        if model not in installed:
            print("Skipped absent model", model)
            continue
        if active():
            raise SystemExit("Another model is active. Run again when Ollama is idle.")
        try:
            for field in ("use_case", "timeline"):
                measure(model, field)
        finally:
            if model in active():
                local("generate", {"model":model, "keep_alive":0, "stream":False})
                for _ in range(30):
                    if model not in active():
                        break
                    time.sleep(1)


if __name__ == "__main__":
    main()
