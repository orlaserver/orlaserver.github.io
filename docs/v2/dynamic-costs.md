# Dynamic Costs

A backend's price does not have to be a constant. Spot-priced GPU capacity gets cheaper at night, a self-hosted model costs whatever electricity costs that hour, and providers revise their per-token rates. This tutorial gives a backend a price that changes over time. You will run a small price service, tell Orla to poll it, and watch the same request cost four times more at peak than off-peak, with the difference recorded on every completion.

## How Orla reads a moving price

A backend normally carries two static columns, `input_cost_per_mtoken` and `output_cost_per_mtoken`, both in dollars per million tokens. Orla multiplies them by each call's token counts and records the result as that completion's `cost_usd`.

A backend whose price moves can instead carry a `cost_source`, a URL Orla polls on a fixed interval. The URL must answer GET with the same two fields:

```json
{"input_cost_per_mtoken": 0.1, "output_cost_per_mtoken": 0.4}
```

While a polled price is live it takes precedence over the static columns, so every completion is priced at the value that was current when it ran. The columns themselves are never rewritten. If a poll fails, Orla keeps the last known price and logs a warning, so a flaky price service degrades to slightly stale prices rather than to completions with no cost. Clearing the `cost_source` returns the backend to its static columns.

How often Orla polls is control-plane state rather than daemon startup configuration, so you change it with `orlactl` while the daemon runs. It defaults to 60s, and the poller re-reads it before every round, so a new value takes effect on the next one.

You need a running daemon and `orlactl` on your PATH, which the [quickstart](v2/quickstart.md) covers, plus [uv](https://docs.astral.sh/uv/) and one registered model to route to. The examples below use the Ollama model from the quickstart.

## A price that cycles

The Orla repo ships a toy price service under `examples/dynamic-costs`. It answers every GET with the contract above, and it alternates between an off-peak and a peak price the way time-of-use electricity pricing does. The first half of each period serves the base price and the second half serves the base price times a multiplier.

```bash
cd orla/examples/dynamic-costs
uv run service.py
```

The service listens on port 9090 and prints each price it serves. By default the base price is $0.10 input and $0.40 output per million tokens, the period is 120 seconds, and the peak multiplier is 4, so the price flips between $0.10/$0.40 and $0.40/$1.60 every minute. `PORT`, `INPUT_COST`, `OUTPUT_COST`, `PERIOD`, and `PEAK_MULTIPLIER` override those defaults. Leave it running and continue in another terminal.

```bash
curl http://127.0.0.1:9090/
```

```json
{"input_cost_per_mtoken": 0.4, "output_cost_per_mtoken": 1.6}
```

A reply like this one means the service is currently in its peak half.

## A backend that polls its price

Register a backend with `--cost-source` pointing at the service, then map a stage to it. The command is the same `backend create` from the quickstart with one extra flag. `--cost-source` stores the URL on the backend record, and the daemon starts polling it on the next round.

```bash
orlactl backend create --name ollama-llama \
  --endpoint http://localhost:11434/v1 \
  --model ollama:llama3.2:1b --api-key-env OLLAMA_API_KEY \
  --max-concurrency 2 --cost-source http://127.0.0.1:9090/

orlactl stage map draft ollama-llama
```

At the default 60s cadence you would wait a minute per price change, so shorten it. This writes the new interval to the control plane, and the running daemon adopts it on its next round without a restart. `orlactl costs policy show` prints the current value.

```bash
orlactl costs policy set --refresh-interval 15s
```

```
cost policy set: refresh_interval=15s
```

The daemon's log confirms the new cadence, then reports each price it picks up:

```
level=INFO msg="costs: refresh interval changed" from=1m0s to=15s
level=INFO msg="costs: live price updated" backend=ollama-llama input_cost_per_mtoken=0.4 output_cost_per_mtoken=1.6
level=INFO msg="costs: live price updated" backend=ollama-llama input_cost_per_mtoken=0.1 output_cost_per_mtoken=0.4
```

An existing backend takes the same flag through a PATCH, and patching `"cost_source": ""` clears it.

## The same call at two prices

Send a completion through the `draft` stage, wait a minute for the price to flip, and send the identical completion again.

```bash
curl -s http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Orla-Stage: draft' \
  -d '{"model":"orla","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}'
```

Orla records every completion with the cost that was live when it ran. Read them back for the stage:

```bash
curl 'http://localhost:8081/api/v1/stages/draft/completions?limit=5'
```

```
10:22:44  tokens 31+10  cost_usd 7.1e-06
10:21:55  tokens 31+10  cost_usd 2.84e-05
```

Both calls used 31 prompt tokens and 10 completion tokens. The first ran at the peak price and cost $0.0000284, which is 31 tokens at $0.40 per million plus 10 tokens at $1.60 per million. The second ran off-peak at a quarter of those rates and cost a quarter as much. Nothing about the agent or the stage changed between the two calls. Only the price did, and the per-stage metrics and `GET /api/v1/costs` aggregates reflect it.

## Takeaways

A cost source turns a backend's price from a constant into a signal. Orla polls it, prices every completion at the value that was current at dispatch, and degrades to the last known price if the source flaps. Both halves live in the control plane, the URL on the backend record and the cadence in the cost policy, so you change either one while the daemon serves traffic. Anything that can serve two JSON fields can drive it: a provider's price page scraped by a sidecar, a spot-price feed, or an electricity tariff, which is what makes cost-aware and power-aware scheduling experiments possible on top of unchanged agents.
