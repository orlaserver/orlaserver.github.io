# Agent Examples

Use an Orla stage for model calls from a Python agent or a coding harness. To run the agent itself on an Orla worker, see [Kitten Examples](kitten-examples.md).

- [Simple Python Agent](example-simple-python.md)
- <a id="pydantic-deep-agents"></a>[Pydantic AI Deep Agent](example-pydantic-deep-agents.md)
- <a id="langchain-deep-agents"></a>[LangChain Deep Agent](example-langchain-deep-agents.md)
- <a id="claude-code"></a>[Claude Code on Orla](example-claude-code.md)
- <a id="codex"></a>[Codex on Orla](example-codex.md)
- <a id="opencode"></a>[OpenCode on Orla](example-opencode.md)
- <a id="pi"></a>[Pi on Orla](example-pi.md)

## Catalog Stage

For the two deep agent examples, install uv and register a backend with tool support as described in the [quickstart](quickstart.md). Map the catalog stage to your backend before running either example.

```bash
orlactl stage map catalog local-qwen
```

<a id="managed-agents-in-kittens"></a>
<a id="local-model-in-a-kitten"></a>
<a id="migrate-a-sprites-agent-to-kittens"></a>

For sandbox setup and migration, see [Kitten Examples](kitten-examples.md).
