# Orla API

Use the Orla server origin as the base URL. The local default is `http://localhost:8081`. Send JSON for inference and configuration requests. For managed sandboxes under `/v1/kittens` or its Sprites-compatible path `/v1/sprites`, see [Sprites API Support](sprites-api.md).

## Inference

Send `X-Orla-Stage` to identify the stage. Use `X-Orla-Workflow-Run` to group related calls and `X-Orla-Mapping` to select a named mapping.

Send an OpenAI Chat Completions request.

```http
POST /v1/chat/completions
```

Send an OpenAI Responses request over HTTP.

```http
POST /v1/responses
```

Send an Anthropic Messages request.

```http
POST /v1/messages
```

Count input tokens with a backend that supports native token counting.

```http
POST /v1/messages/count_tokens
```

Generate a Gemini response.

```http
POST /v1beta/models/{model}:generateContent
```

Stream a Gemini response as server-sent events.

```http
POST /v1beta/models/{model}:streamGenerateContent?alt=sse
```

For feedback on a Chat Completions call, take the completion ID from the response body’s `id`. For the other generation formats, read `X-Orla-Completion-ID`. See the [inference protocol details](https://github.com/harvard-cns/orla/blob/main/docs/proxy.md).

## Tools and Feedback

Invoke a registered tool backend through a stage.

```http
POST /v1/tools/{kind}
```

Record feedback for a completion.

```http
POST /v1/feedback
```

## Backends

Register a backend.

```http
POST /api/v1/backends
```

List registered backends.

```http
GET /api/v1/backends
```

Inspect a backend by name.

```http
GET /api/v1/backends/{name}
```

Update selected backend settings.

```http
PATCH /api/v1/backends/{name}
```

Remove a backend registration.

```http
DELETE /api/v1/backends/{name}
```

## Stages

List stages.

```http
GET /api/v1/stages
```

Inspect a stage’s settings.

```http
GET /api/v1/stages/{id}
```

Set the configuration for a stage.

```http
PUT /api/v1/stages/{id}
```

Update selected stage settings.

```http
PATCH /api/v1/stages/{id}
```

Delete a stage.

```http
DELETE /api/v1/stages/{id}
```

## Mappings

Save a named mapping.

```http
POST /api/v1/mappings
```

List saved mappings.

```http
GET /api/v1/mappings
```

Read a mapping by name.

```http
GET /api/v1/mappings/{name}
```

Remove a named mapping.

```http
DELETE /api/v1/mappings/{name}
```

## Policies

Inspect the configuration for dynamic backend selection.

```http
GET /api/v1/stage-mapper
```

Configure the external mapper. See [Dynamic Stage Mapping](stage-mapper.md).

```http
PUT /api/v1/stage-mapper
```

Read the active scheduling policy.

```http
GET /api/v1/scheduler/policy
```

Set the policy for choosing the next queued request. See [Custom Scheduling](custom-scheduler.md).

```http
PUT /api/v1/scheduler/policy
```

Read the current price refresh interval.

```http
GET /api/v1/costs/policy
```

Set the interval in milliseconds with `refresh_interval_ms`. See [Dynamic Pricing](dynamic-costs.md).

```http
PUT /api/v1/costs/policy
```

## Measurements

List calls for a stage.

```http
GET /api/v1/stages/{id}/completions
```

Read feedback for a stage.

```http
GET /api/v1/stages/{id}/feedback
```

Read metrics for a stage.

```http
GET /api/v1/stages/{id}/metrics
```

List calls for one run using its `X-Orla-Workflow-Run` value. To inspect saved inputs and outputs, enable [Request and Response Capture](capturing-io.md) before the run.

```http
GET /api/v1/workflows/{run}/completions
```

Read cost totals by mapping.

```http
GET /api/v1/costs
```

## Health and Monitoring

Check whether the daemon is alive.

```http
GET /healthz
```

Check whether the daemon can reach its database.

```http
GET /readyz
```

Collect metrics in Prometheus format.

```http
GET /metrics
```
