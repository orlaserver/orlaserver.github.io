# Look Up Prices With LangChain Deep Agents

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

Use the `catalog` stage with LangChain Deep Agents. Save the following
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
to the run ID printed by your agent.

```bash
curl http://localhost:8081/api/v1/stages/catalog/completions
```
