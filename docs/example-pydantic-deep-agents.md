# Pydantic AI Deep Agent

Follow the [catalog stage setup](agent-examples.md#catalog-stage) before running this example.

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
