# Use Codex With an Orla Stage

Register a native OpenAI Responses backend for Codex. The
`openai-responses:` prefix selects the native protocol. Set `OPENAI_API_KEY`
in the daemon's environment and choose a model available to that key.

```bash
orlactl backend create --name codex-model --endpoint https://api.openai.com/v1 \
  --model openai-responses:gpt-6.1-sol --api-key-env OPENAI_API_KEY
```

Map the `codex` stage to the registered backend.

```bash
orlactl stage map codex codex-model
```

Save the following settings in `~/.codex/orla.config.toml`. Use HTTP for
Responses requests and configure Codex to compact context locally. Keep
a session on the same upstream account when you use chained Responses
requests.

```toml
model = "gpt-6.1-sol"
model_provider = "orla"

[model_providers.orla]
name = "Orla"
base_url = "http://127.0.0.1:8081/v1"
wire_api = "responses"
supports_websockets = false
http_headers = { "X-Orla-Stage" = "codex" }
capabilities = { remote_compaction = "unsupported" }
```

Start Codex from your project directory. Use `--profile orla` to load the
settings for this session.

```bash
codex --profile orla
```

See the [Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference)
and the [Orla inference reference](https://github.com/harvard-cns/orla/blob/main/docs/proxy.md#inference-formats).
