# Python in a Kitten

Run a Python agent on an Orla worker and retrieve its result after the process exits. This example uses the Pydantic AI test model so you can try it without an inference account. Set `ORLA_ADDR` and `ORLA_KITTEN_TOKEN` for your deployment as described in the [Kittens guide](kittens.md).

From your local terminal, create a kitten for this run.

```bash
orlactl kitten create olive
```

Install Pydantic AI on the worker.

```bash
orlactl kitten exec olive -- python -m pip install pydantic-ai-slim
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
orlactl kitten exec olive -- python -c "$(cat agent.py)"
```

Read the saved result in a second call. You should see `kitten online` again.

```bash
orlactl kitten exec olive -- cat /tmp/agent-result
```

To try a harness in Olive, continue to [Claude Code and Codex](example-kitten-harnesses.md). Otherwise, delete Olive when you finish.

```bash
orlactl kitten rm olive
```

To run a model-backed agent in a kitten, follow the [catalog tool loop example](https://github.com/harvard-cns/orla/tree/main/examples/kittens#run-a-tool-loop-through-an-orla-stage).
