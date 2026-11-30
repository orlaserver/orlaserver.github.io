# Use Claude Code With an Orla Stage

Use a native Anthropic Messages backend that supports token counting.
Register it with `orlactl`. The `anthropic-messages:` prefix selects the
native protocol. Set `ANTHROPIC_API_KEY` in the daemon's environment.

```bash
orlactl backend create --name sonnet --endpoint https://api.anthropic.com \
  --model anthropic-messages:claude-sonnet-5-5 --api-key-env ANTHROPIC_API_KEY
```

Map the `claude-code` stage to the registered backend.

```bash
orlactl stage map claude-code sonnet
```

Start Claude Code with Orla's root URL and the stage header. For a local
daemon, use the placeholder token below. For a deployment behind an
authenticating proxy, use a credential for that proxy.

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8081 \
  ANTHROPIC_AUTH_TOKEN=orla \
  ANTHROPIC_CUSTOM_HEADERS='X-Orla-Stage: claude-code' \
  claude --model claude-sonnet-5-5
```

See [Claude Code gateway configuration](https://code.claude.com/docs/en/llm-gateway).
