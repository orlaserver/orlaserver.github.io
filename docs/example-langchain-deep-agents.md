# LangChain Deep Agent

Follow the [catalog stage setup](agent-examples.md#catalog-stage) before running this example.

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
