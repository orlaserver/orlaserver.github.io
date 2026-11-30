# Run a Pydantic AI Agent With Ollama in a Kitten

Run a Pydantic AI inventory agent in Olive. The agent calls a Python tool to count boxes on two shelves and asks a local Qwen model for the total. You can read the answer from a file after the agent exits.

Connect to your deployment using the [Kittens guide](kittens.md). On the computer running Ollama, download the model.

```bash
ollama pull qwen3:4b-instruct
```

In your local terminal, set the Ollama URL as seen from inside the kitten. This example uses Docker on a Mac with Ollama reachable on the host.

```bash
export OLLAMA_BASE_URL=http://host.docker.internal:11434/v1
```

Create Olive for this run. Choose another name if Olive already exists.

```bash
orlactl kitten create olive
```

Install Pydantic AI with its OpenAI-compatible client inside Olive.

```bash
orlactl kitten exec olive -- python -m pip install 'pydantic-ai-slim[openai]'
```

Download the inventory script to your local machine. You can inspect the [agent source](https://github.com/harvard-cns/orla/blob/main/examples/kittens/olive.py) before running it.

```bash
curl --fail --silent --show-error --output olive.py https://raw.githubusercontent.com/harvard-cns/orla/main/examples/kittens/olive.py
```

Run the script inside Olive. Pass the Ollama URL from your shell with `--env`. Look for shelf counts of 12 and 7 and a total of 19.

```bash
orlactl kitten exec --env OLLAMA_BASE_URL olive -- python -c "$(cat olive.py)"
```

Read the saved answer from a second command.

```bash
orlactl kitten exec olive -- cat answer.txt
```

Delete this example kitten when you finish.

```bash
orlactl kitten rm olive
```
