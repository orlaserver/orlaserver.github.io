# Look Up Prices With Pydantic Deep Agents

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
