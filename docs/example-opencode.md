# Use OpenCode With an Orla Stage

Use OpenCode 2 and the local backend from the [quickstart](quickstart.md).
Map the `opencode` stage to `local-qwen`.

```bash
orlactl stage map opencode local-qwen
```

Add this provider to your project's `opencode.json`. Set `baseURL` to
Orla and send `X-Orla-Stage` on each model call. Use `orla` as the
placeholder key for a local daemon.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "orla": {
      "name": "Orla",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8081/v1",
        "apiKey": "orla"
      },
      "headers": {
        "X-Orla-Stage": "opencode"
      },
      "models": {
        "local": { "name": "Orla local backend" }
      }
    }
  }
}
```

Send one prompt through Orla. Use `--model` to select the provider and
model entry you just configured.

```bash
opencode run --model orla/local "Explain what a unit test is in one sentence."
```

See [OpenCode provider configuration](https://opencode.ai/docs/providers/).
