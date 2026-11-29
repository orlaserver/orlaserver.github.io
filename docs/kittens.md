# Run an agent in a kitten

Orla Kittens is an open-source, self-hosted alternative to Fly.io’s Sprites for running agents in persistent sandboxes. You can disconnect from a running agent and reattach to the same process later. To roll back file changes, save a filesystem checkpoint and restore it under the same kitten name.

## Connect to Orla

Ask your operator for the Orla endpoint and a kitten access token. Set `ORLA_ADDR` to the endpoint and `ORLA_KITTEN_TOKEN` to the token in your shell. Anyone with this token can manage all kittens on the endpoint. Use a separate deployment for each trust boundary.

Install the CLI from the same revision as your Orla server.

```bash
go install github.com/harvard-cns/orla/cmd/orlactl@main
```

Operators need PostgreSQL and an [OpenSandbox worker](https://github.com/alibaba/OpenSandbox/tree/main/server) with PTY and snapshot support. On the Orla server, set `ORLA_KITTEN_TOKEN`, `OPEN_SANDBOX_DOMAIN`, `OPEN_SANDBOX_PROTOCOL`, and the worker credential `OPEN_SANDBOX_API_KEY`. Use HTTPS for remote connections. Keep worker credentials on the server.

## Create a kitten

Create a kitten named research. The default image includes Python 3.12. Use the name in later commands.

```bash
orlactl kitten create research
```

## Run a Python agent

Open a shell in the kitten with `-t` to get an interactive terminal. Run the installation and script commands inside this shell.

```bash
orlactl kitten exec -t research -- sh
```

Install Pydantic AI for the example.

```bash
python -m pip install pydantic-ai-slim
```

Save the agent as `agent.py`. With the test model you can run it without an inference account.

```bash
cat > agent.py <<'PYTHON'
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(custom_output_text="kitten online"))
result = agent.run_sync("Report status")
Path("/tmp/agent-result").write_text(result.output)
print(result.output)
PYTHON
```

Run the script. You should see `kitten online`.

```bash
python agent.py
```

Return to your local terminal. You can open the kitten again to edit or rerun the script.

```bash
exit
```

## Run Claude Code or Codex

Use the same kitten to work on `agent.py` with either harness. Run the commands below from your local terminal.

Update the Debian package index in the default kitten image.

```bash
orlactl kitten exec research -- apt-get update
```

Install npm and Git in the kitten.

```bash
orlactl kitten exec research -- apt-get install -y npm git
```

### Claude Code

Install Claude Code in the kitten.

```bash
orlactl kitten exec research -- npm install -g @anthropic-ai/claude-code
```

Launch Claude Code with your locally exported Anthropic API key. Approve use of the key if prompted. Try asking “What does agent.py write to disk?”

```bash
orlactl kitten exec -t --env ANTHROPIC_API_KEY research -- claude
```

### Codex

Install Codex in the kitten.

```bash
orlactl kitten exec research -- npm install -g @openai/codex
```

Start device sign-in. Open the displayed URL in your local browser and enter the code. Use this option in a kitten where you can store your account credentials.

```bash
orlactl kitten exec -t research -- codex login --device-auth
```

Launch Codex. Try asking “Explain how I can change the output of agent.py.”

```bash
orlactl kitten exec -t research -- codex
```

To send model calls through Orla, use an endpoint reachable from inside the kitten. Follow the stage configuration for your harness in the [agent examples](agent-examples.md).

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

## Use the Kittens API

You can call Orla from any language. Use HTTP to create, list, or delete kittens and to save or restore filesystem checkpoints. To execute a command or reattach to a terminal, connect to the exec endpoint over WebSocket using the Sprites message format.

List your kittens from your local terminal with the same endpoint and token you use for `orlactl`.

```bash
curl --fail --show-error --silent \
  -H "Authorization: Bearer $ORLA_KITTEN_TOKEN" \
  "$ORLA_ADDR/v1/sprites"
```

### Go example

Create a kitten and run Python with the official Sprites Go SDK. We test these operations against `github.com/superfly/sprites-go` v0.2.2.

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
