# Use Pi With an Orla Stage

Map the `pi` stage to the local backend from the [quickstart](quickstart.md).

```bash
orlactl stage map pi local-qwen
```

Add the `orla` provider to `~/.pi/agent/models.json`. Use the Chat
Completions API and send the stage header with each request. For a local
daemon, use the placeholder key shown here.

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "orla": {
      "baseUrl": "http://127.0.0.1:8081/v1",
      "api": "openai-completions",
      "apiKey": "orla",
      "headers": {
        "X-Orla-Stage": "pi"
      },
      "models": [
        { "id": "local" }
      ]
    }
  }
}
```

Send a prompt with `--print` to get one response in your terminal.
Use `--model` to select the Orla entry.

```bash
pi --model orla/local --print "Explain what a unit test is in one sentence."
```

See [Pi model configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models-configuration.md).
