# Migrating From Sprites

To run an existing Sprites API client against Kittens, point it at your Orla server and use an Orla kitten token. This example uses the same Python agent on both endpoints. The agent runs locally with Ollama. Its tool uses Fly’s Python SDK to read `/etc/os-release` inside the selected sandbox.

![Terminal demo of the same Python agent identifying the operating system on a Fly Sprite and an Orla kitten](sprites-migration.gif)

## The Client Change

Pass the server origin when you initialize the client. Fly’s SDK adds the API path. If your application already reads the base URL and token from configuration, you only need to change those values.

```python
client = SpritesClient(
    token=os.environ["SPRITE_TOKEN"],
    base_url=os.getenv("SPRITE_BASE_URL", "https://api.sprites.dev"),
)
```

The tool uses the same SDK call on both services.

```python
release = (sandbox.filesystem("/etc") / "os-release").read_text()
```

## Try It on Kittens

You need uv, Ollama, and a managed Orla endpoint with file read support. Set `ORLA_ADDR` and `ORLA_KITTEN_TOKEN` as described in the [Kittens guide](kittens.md). You can try the example without a Fly account.

Download the [Python agent](https://github.com/harvard-cns/orla/blob/main/examples/kittens/sprites_agent.py). Its script metadata pins the dependencies for uv.

```bash
curl -fsSL https://raw.githubusercontent.com/harvard-cns/orla/main/examples/kittens/sprites_agent.py -o agent.py
```

Download the model to your local Ollama server.

```bash
ollama pull qwen3:4b-instruct
```

Point the agent at the local Ollama server.

```bash
export OLLAMA_BASE_URL=http://localhost:11434/v1
```

Create a kitten for the agent to inspect.

```bash
orlactl kitten create olive
```

Run the agent with your Orla endpoint and token. The first output line comes from the sandbox file. The second is the model’s answer.

```bash
SPRITE_BASE_URL="$ORLA_ADDR" SPRITE_TOKEN="$ORLA_KITTEN_TOKEN" SPRITE_NAME=olive uv run agent.py
```

Delete the example kitten when you finish.

```bash
orlactl kitten rm olive
```

Before switching your own agent, check the [supported Sprites operations](sprites-api.md). This example exercises file reads. Existing files, sessions, and checkpoints stay on the deployment where you created them.
