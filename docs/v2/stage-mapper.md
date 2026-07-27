# Using a dynamic stage mapper

A stage normally routes to the backend an operator set with `orlactl stage map`, a choice that holds until someone changes it. A dynamic stage mapper makes that choice per request instead: on every call, Orla asks an external service to map the stage, sending it every candidate backend with live prices and queue state. This tutorial routes a stage to whichever backend is cheapest right now, then breaks the mapper service on purpose to show that routing degrades instead of availability.

The stage mapper chooses **which backend** serves a request. It is the sibling of the [custom scheduler](v2/custom-scheduler.md), which chooses **which queued request** a backend admits next. The two hooks compose: the mapper picks the backend, the scheduler orders its queue.

## Prerequisites

You need a working Orla setup from the [Quickstart](v2/quickstart.md), so Postgres running, Orla built, and the two Ollama models pulled. You also need [uv](https://docs.astral.sh/uv/) to run the example service.

## Two backends at two prices

Register the two quickstart models as backends, this time with costs, priced in dollars per million tokens. The prices are what the mapper will route on, and the gap is deliberately wide so the decision is visible.

```bash
orlactl backend create --name qwen-05b --endpoint http://localhost:11434/v1 \
  --model ollama:qwen2.5:0.5b --api-key-env OLLAMA_API_KEY --max-concurrency 2 \
  --input-cost 0.5 --output-cost 1.0

orlactl backend create --name llama-1b --endpoint http://localhost:11434/v1 \
  --model ollama:llama3.2:1b --api-key-env OLLAMA_API_KEY --max-concurrency 2 \
  --input-cost 5.0 --output-cost 10.0

orlactl stage map draft llama-1b
```

The `draft` stage is statically mapped to `llama-1b`, the expensive one. A request proves it. The `model` field on the response names the backend that served the call.

```bash
curl -s http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Orla-Stage: draft' \
  -d '{"model":"set-by-orla","messages":[{"role":"user","content":"Say hi in three words."}]}'
```

```
"model": "llama-1b"
```

## The mapper service

The Orla repo ships a minimal stage mapper under `examples/mapper_service`. Its rule is one line: among candidates whose circuit is closed and that have a price, the lowest input price wins.

```bash
cd examples/mapper_service
just run
```

Leave it running. It answers on `http://127.0.0.1:8091/v1/map`.

## Point Orla at it

The stage mapper is control-plane state, managed with `orlactl` like everything else. It is stored in Postgres, applies to the next request immediately, and survives restarts. `--timeout-ms` bounds how long Orla waits for each decision.

```bash
orlactl stage mapper set --url http://127.0.0.1:8091/v1/map --timeout-ms 50
```

Send the same request again.

```
"model": "qwen-05b"
```

The stage's static mapping still says `llama-1b`, but the mapper saw both candidates, `qwen-05b` at $0.50 per million input tokens against $5.00, and chose the cheap one. Nothing about the agent changed. `orlactl stage mapper disable` reverts to static routing, and the same request comes back served by `llama-1b` again.

## What the mapper sees

For each decision Orla POSTs the stage, the request's `X-Orla-Tag-*` tags, the static mapping, and one candidate per registered LLM backend:

```json
{
  "stage": "draft",
  "current": "llama-1b",
  "candidates": [
    {"name": "qwen-05b", "input_cost_per_mtoken": 0.5, "output_cost_per_mtoken": 1.0,
     "queue_depth": 0, "in_flight": 0, "capacity": 2, "circuit": "closed"},
    {"name": "llama-1b", "input_cost_per_mtoken": 5.0, "output_cost_per_mtoken": 10.0,
     "queue_depth": 0, "in_flight": 1, "capacity": 2, "circuit": "closed"}
  ]
}
```

The costs are the prices Orla will bill the completion at. A backend with a polled [cost source](v2/dynamic-costs.md) shows its live price here, so a mapper routing on cost is routing on the same number the completion is recorded with. The service answers with one backend name, or an empty string to decline, which keeps the stage on its static mapping.

## Break it on purpose

Stop the mapper service and send the request again.

```
"model": "llama-1b"
```

The request served fine, back on the static mapping. A stage mapper is a routing hint, never a gate on availability: a timeout, an error, or an answer naming a backend Orla did not offer all fall back to the static mapping with a warning in the log. The decisions are counted on the Prometheus endpoint:

```bash
curl -s http://localhost:8081/metrics | grep stage_mapper
```

```
orla_stage_mapper_decisions_total{outcome="fallback_error"} 1
orla_stage_mapper_decisions_total{outcome="ok"} 1
```

Alert on the `fallback_*` outcomes climbing. A mapper you are still tuning cannot take your traffic down, and the counters tell you when it is failing quietly.

## Where it sits among the routing controls

Three things can now decide a stage's backend, and they layer in a fixed order. An `X-Orla-Mapping` variant on the request wins outright, because a variant is an explicit per-request pin for shadow testing. Otherwise the dynamic stage mapper is asked, and its answer is validated against the candidates Orla offered. Otherwise the static mapping applies. A mapper that declines, fails, or answers nonsense lands you exactly where you were without one.

## Write your own

The service is one HTTP endpoint that receives the candidates and returns a name. Swap the cheapest-price rule in `app.py` for anything computable from what Orla sends: route a tenant tag to a dedicated backend, keep long prompts off small models, skip candidates whose queue is deep, or follow live electricity prices across grid regions, which is exactly what the [spatial-shifting experiment](https://github.com/harvard-cns/orla/tree/main/examples/energy-pricing/spatial-shifting) in the Orla repo does with this same contract. The full request and response shape is in `docs/proxy.md` in the Orla repo.
