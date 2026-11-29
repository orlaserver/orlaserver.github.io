# Agent examples

## Managed agents in Kittens

Run a Python agent on an Orla worker and retrieve its result after the process exits. This example uses the Pydantic AI test model so you can try it without an inference account. Set `ORLA_ADDR` and `ORLA_KITTEN_TOKEN` for your deployment as described in the [Kittens guide](kittens.md).

From your local terminal, create a kitten for this run.

```bash
orlactl kitten create status-demo
```

Install Pydantic AI on the worker.

```bash
orlactl kitten exec status-demo -- python -m pip install pydantic-ai-slim
```

Save the following Python code as `agent.py` on your local machine.

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(custom_output_text="kitten online"))
result = agent.run_sync("Report status")
Path("/tmp/agent-result").write_text(result.output)
print(result.output)
```

From the directory containing `agent.py`, run the script on the worker. Your local shell reads the script and passes its source to Python inside the kitten. Expect `kitten online`.

```bash
orlactl kitten exec status-demo -- python -c "$(cat agent.py)"
```

Read the saved result in a second call. You should see `kitten online` again.

```bash
orlactl kitten exec status-demo -- cat /tmp/agent-result
```

Delete the kitten when you finish.

```bash
orlactl kitten rm status-demo
```

To run a model-backed agent in a kitten, follow the [catalog tool loop example](https://github.com/harvard-cns/orla/tree/main/examples/kittens#run-a-tool-loop-through-an-orla-stage).

## Configure inference for the framework examples

Use Orla for the model calls inside an agent. In the Python examples, you
set `X-Orla-Stage` to `catalog` on every model call. You also send a run ID
to group the calls from the tool loop. For the Python examples, install
uv and follow the [quickstart](quickstart.md) to register a local Ollama
backend. You can also use another Chat Completions backend with tool support.
The Python clients use `orla` as a placeholder key for the local daemon.

Map the `catalog` stage to that backend. Use your backend's name if it differs
from `local-qwen`.

```bash
orlactl stage map catalog local-qwen
```

## Pydantic Deep Agents

Run the catalog example to calculate the price of one notebook and two pens.
You use a local Python function to look up the prices. Pydantic Deep Agents
handles the tool loop. The example prints the total, the run ID, and the
completion IDs.

Get the code and its lockfile from the Orla repository.

```bash
git clone https://github.com/harvard-cns/orla.git
```

Enter the Pydantic example directory.

```bash
cd orla/examples/react
```

Run the example with its locked dependencies. Expect a total of `$7.00`.
Use Python 3.11.5 or later.

```bash
uv run --locked run.py
```

See the [Pydantic Deep Agents example source](https://github.com/harvard-cns/orla/tree/main/examples/react).

## LangChain Deep Agents

Use the same `catalog` stage with LangChain Deep Agents. Save the following
code as `catalog_agent.py`. Use Chat Completions for this example by setting
`use_responses_api=False`.

```python
from typing import Literal
from uuid import uuid4

from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI


def lookup_price(item: Literal["notebook", "pen"]) -> int:
    """Look up the catalog price in cents."""
    return {"notebook": 450, "pen": 125}[item]


run_id = str(uuid4())
model = ChatOpenAI(
    model="orla",
    base_url="http://127.0.0.1:8081/v1",
    api_key="orla",
    use_responses_api=False,
    default_headers={"X-Orla-Stage": "catalog", "X-Orla-Workflow-Run": run_id},
)
agent = create_deep_agent(
    model=model,
    tools=[lookup_price],
    system_prompt="Look up each item before answering. Give the total in dollars.",
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "How much do one notebook and two pens cost?"}]}
)
print(result["messages"][-1].text)
print(f"Run ID: {run_id}")
```

Run the script with Python 3.11 or later. Use `--with` to install the two
pinned packages for this command. Use `--no-project` to run the standalone
script without a project configuration. Expect a total of `$7.00`.

```bash
uv run --no-project --with deepagents==0.7.43 --with langchain-openai==1.8.5 catalog_agent.py
```

Read the recent completions for the catalog stage. Match `workflow_run`
to the run ID printed by either example.

```bash
curl http://localhost:8081/api/v1/stages/catalog/completions
```

## Claude Code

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

## Codex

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

## OpenCode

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

## Pi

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
