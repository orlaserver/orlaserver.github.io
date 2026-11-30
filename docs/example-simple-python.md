# Simple Python Agent

Use the `answer` stage from the [quickstart](quickstart.md) for an agent that answers questions about plants. Save the following script as `agent.py`. The stage header selects the backend you mapped in Orla.

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

provider = OpenAIProvider(base_url="http://localhost:8081/v1", api_key="orla")
model = OpenAIChatModel("orla", provider=provider)
agent = Agent(model, instructions="Explain plant biology in one sentence.")
result = agent.run_sync(
    "Why do cacti store water?",
    model_settings={"extra_headers": {"X-Orla-Stage": "answer"}},
)
print(result.output)
```

Run the script with uv to install the OpenAI-compatible client and print the answer.

```bash
uv run --with 'pydantic-ai-slim[openai]' agent.py
```
