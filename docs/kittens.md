# Run an agent in a kitten

Orla Kittens is an open-source, self-hosted alternative to Fly.io’s Sprites for running agents in persistent sandboxes. You can disconnect from a running agent and reattach to the same process later. To roll back file changes, save a filesystem checkpoint and restore it under the same kitten name.

## Connect to Orla

Ask your operator for the Orla endpoint and a kitten access token. Set `ORLA_ADDR` to the endpoint and `ORLA_KITTEN_TOKEN` to the token in your shell. Anyone with this token can manage all kittens on the endpoint. Use a separate deployment for each trust boundary.

Install the CLI from the same revision as your Orla server.

```bash
go install github.com/harvard-cns/orla/cmd/orlactl@main
```

Operators need PostgreSQL and an [OpenSandbox worker](https://github.com/alibaba/OpenSandbox/tree/main/server) with PTY and snapshot support. On the Orla server, set `ORLA_KITTEN_TOKEN`, `OPEN_SANDBOX_DOMAIN`, `OPEN_SANDBOX_PROTOCOL`, and the worker credential `OPEN_SANDBOX_API_KEY`. Use HTTPS for remote connections. Keep worker credentials on the server.

## Run a harness

Create a kitten named research. The default image includes Python 3.12. Use the name in later commands.

```bash
orlactl kitten create research
```

Install Pydantic AI inside the kitten.

```bash
orlactl kitten exec research -- python -m pip install pydantic-ai-slim
```

Run an agent with the Pydantic AI test model. The example works without an inference account and writes the result to disk.

```bash
orlactl kitten exec research -- python -c '
from pathlib import Path
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(custom_output_text="kitten online"))
result = agent.run_sync("Report status")
Path("/tmp/agent-result").write_text(result.output)
print(result.output)
'
```

For your own agent, install its code and dependencies inside the kitten. Pass its usual launch command to `orlactl kitten exec`. To send inference requests through Orla, configure the harness with an Orla proxy URL reachable from the worker and a stage header.

For example, if your image includes a Python agent at `/app/agent.py`, export its endpoint and credential locally. Pass those variables by name for the invocation.

```bash
orlactl kitten exec --env OPENAI_BASE_URL --env OPENAI_API_KEY research -- python /app/agent.py
```

## Checkpoint and restore

Request a checkpoint after your agent has saved its session and finished writing files.

```bash
snapshot=$(orlactl kitten checkpoint research)
```

Restore the saved files under the same kitten name. Restoring replaces the running environment and ends its processes.

```bash
orlactl kitten restore research "$snapshot"
```

Read the saved agent result.

```bash
orlactl kitten exec research -- cat /tmp/agent-result
```

## Reconnect to a running program

Start an interactive shell. You can launch an agent from this shell.

```bash
orlactl kitten exec -t research -- sh
```

If your connection drops, list the sessions for this kitten.

```bash
orlactl kitten sessions research
```

Reconnect with the session ID from the list.

```bash
orlactl kitten attach research SESSION_ID
```

## Use the Sprites Go SDK

Configure the SDK with the same endpoint and token. With version 0.2.2 you can create a kitten, execute commands, reattach to a terminal, and restore a filesystem checkpoint.

```go
client := sprites.New(os.Getenv("ORLA_KITTEN_TOKEN"), sprites.WithBaseURL(os.Getenv("ORLA_ADDR")))
kitten, err := client.CreateSprite(ctx, "research", nil)
if err != nil {
    return err
}
return kitten.CommandContext(ctx, "python", "--version").Run()
```

For interactive input, use a terminal session. Foreground commands return text one line at a time. Use checkpoints to preserve files. To keep a live process, disconnect from its terminal and attach again later.

Delete the kitten and its checkpoints when you finish.

```bash
orlactl kitten rm research
```

## Test a deployment

From an Orla checkout, run the integration test against a disposable deployment. Use an operator token for that deployment. The test creates a kitten, disconnects from a running shell, reattaches, restores a checkpoint, and deletes the kitten.

```bash
ORLA_KITTEN_TEST_URL="$ORLA_ADDR" go test -race ./internal/kittens -count=1 -run '^TestReconnectAndRestore$'
```
