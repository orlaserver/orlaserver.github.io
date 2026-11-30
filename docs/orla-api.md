# Orla API

Use the Orla server origin as the base URL. The local default is `http://localhost:8081`. Send JSON for inference and configuration requests. For managed sandboxes under `/v1/sprites`, see [Sprites API Support](sprites-api.md).

## Inference

Send `X-Orla-Stage` to identify the stage. Use `X-Orla-Workflow-Run` to group related calls and `X-Orla-Mapping` to select a named mapping.

- `POST /v1/chat/completions` accepts OpenAI Chat Completions requests.
- `POST /v1/responses` accepts OpenAI Responses requests over HTTP.
- `POST /v1/messages` accepts Anthropic Messages requests. Use `POST /v1/messages/count_tokens` with a backend that supports native token counting.
- `POST /v1beta/models/{model}:generateContent` accepts Gemini requests. For streaming, use `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`.

For feedback on a Chat Completions call, take the completion ID from the response body’s `id`. For the other generation formats, read `X-Orla-Completion-ID`. See the [inference protocol details](https://github.com/harvard-cns/orla/blob/main/docs/proxy.md).

## Tools and Feedback

- `POST /v1/tools/{kind}` invokes a registered tool backend through a stage.
- `POST /v1/feedback` records feedback for a completion.

## Backends, Stages, and Mappings

These paths start with `/api/v1`.

- **Backends.** Use `POST /backends` to register a backend and `GET /backends` to list registrations. Use `GET`, `PATCH`, or `DELETE /backends/{name}` to inspect, update, or remove a registration.
- **Stages.** Use `GET /stages` to list stages. Use `GET`, `PUT`, `PATCH`, or `DELETE /stages/{id}` to inspect, set, update, or remove a stage.
- **Mappings.** Use `POST /mappings` to save a named mapping and `GET /mappings` to list them. Use `GET` or `DELETE /mappings/{name}` to inspect or remove one.

## Policies

Use `GET` to inspect each configuration and `PUT` to set it.

- `/api/v1/stage-mapper` configures backend selection for individual requests. See [Dynamic Stage Mapping](stage-mapper.md).
- `/api/v1/scheduler/policy` configures how to select the next queued request. See [Custom Scheduling](custom-scheduler.md).
- `/api/v1/costs/policy` sets the price refresh interval in milliseconds with `refresh_interval_ms`. See [Dynamic Pricing](dynamic-costs.md).

## Measurements

- `GET /api/v1/stages/{id}/completions` lists calls for a stage.
- `GET /api/v1/stages/{id}/feedback` reads feedback for that stage.
- `GET /api/v1/stages/{id}/metrics` reads stage metrics.
- `GET /api/v1/workflows/{run}/completions` lists calls for one run. Use the value sent in `X-Orla-Workflow-Run`. To inspect saved inputs and outputs, enable [Request and Response Capture](capturing-io.md) before the run.
- `GET /api/v1/costs` reads cost totals by mapping.

## Health and Monitoring

Use `GET /healthz` to check that the daemon is alive. Use `GET /readyz` to check database readiness. Scrape `GET /metrics` for Prometheus metrics.
