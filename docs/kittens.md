# Run an agent in a kitten

Orla Kittens is an open-source, self-hosted alternative to [Fly.io’s Sprites](https://fly.io/sprites/) for running agents in persistent sandboxes. You can disconnect from a running agent and reattach to the same process later. To roll back file changes, save a filesystem checkpoint and restore it under the same kitten name.

**Proposed worker pool.** Four agents need to run. With three slots and one kept spare, two agents run at a time. Luna and Olive run first while Hazel and Cleo wait. A frozen agent keeps its disk state and uses no worker slot.

![Four agents take turns on three workers. Hazel moves from the waiting queue into the spare slot, Olive joins the queue, and Olive’s old slot becomes the spare.](kitten-checkpoint.png)

To give Hazel a turn, save Olive’s state and release slot 2, then restore Hazel into slot 3. Cleo is next in line. Luna stays in slot 1.

Today you can checkpoint and restore a running kitten. Releasing its worker while retaining the checkpoint for later use would require a new lifecycle operation. Deleting the kitten also deletes its checkpoints.

## Connect to Orla

Ask your operator for the Orla endpoint and a kitten access token. Set `ORLA_ADDR` to the endpoint and `ORLA_KITTEN_TOKEN` to the token in your shell. Anyone with this token can manage all kittens on the endpoint. Use a separate deployment for each trust boundary.

Install the CLI from the same revision as your Orla server.

```bash
go install github.com/harvard-cns/orla/cmd/orlactl@main
```

Operators need PostgreSQL and an [OpenSandbox worker](https://github.com/alibaba/OpenSandbox/tree/main/server) with PTY and snapshot support. On the Orla server, set `ORLA_KITTEN_TOKEN`, `OPEN_SANDBOX_DOMAIN`, `OPEN_SANDBOX_PROTOCOL`, and the worker credential `OPEN_SANDBOX_API_KEY`. Use HTTPS for remote connections. Keep worker credentials on the server.

## Create a kitten

Create a kitten named `olive`. The default image includes Python 3.12. Use the name in later commands.

```bash
orlactl kitten create olive
```

## Run a Python agent

To run this example from a checkout, follow the [managed agent example in the Orla repository](https://github.com/harvard-cns/orla/tree/main/examples/kittens).

Open a shell in the kitten with `-t` to get an interactive terminal. Use this shell for the rest of the Python example.

```bash
orlactl kitten exec -t olive -- sh
```

Install Pydantic AI for the example.

```bash
python -m pip install pydantic-ai-slim
```

Inside the kitten, save the following Python code as `agent.py`. You can run it with the test model without an inference account.

```python
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

agent = Agent(TestModel(custom_output_text="kitten online"))
result = agent.run_sync("Report status")
Path("/tmp/agent-result").write_text(result.output)
print(result.output)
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

Install your chosen CLI inside the `olive` kitten. Run the examples from your local terminal after you have saved and run `agent.py`.

### Claude Code

With `ANTHROPIC_API_KEY` exported locally, pass the key into the kitten by name. Use `-p` to ask Claude Code a question and print its answer.

```bash
orlactl kitten exec --env ANTHROPIC_API_KEY olive -- claude -p \
  'Read agent.py. Which file does it write? Reply with just the absolute path.'
```

The expected answer is `/tmp/agent-result`.

### Codex

Export your OpenAI API key locally as `CODEX_API_KEY`. Use `codex exec` to run one prompt. The example directory has no Git repository, so include `--skip-git-repo-check`.

```bash
orlactl kitten exec --env CODEX_API_KEY olive -- codex exec --skip-git-repo-check \
  'Read /tmp/agent-result. Reply with just the text in the file.'
```

The expected answer is `kitten online`.

To send model calls through Orla, use an endpoint reachable from inside the kitten. Follow the stage configuration for your harness in the [agent examples](agent-examples.md).

## Checkpoint and restore

Request a checkpoint after your agent has saved its session and finished writing files.

```bash
snapshot=$(orlactl kitten checkpoint olive)
```

Restore the saved files under the same kitten name. Restoring replaces the running environment and ends its processes.

```bash
orlactl kitten restore olive "$snapshot"
```

Read the saved agent result.

```bash
orlactl kitten exec olive -- cat /tmp/agent-result
```

## Reconnect to a running program

Start an interactive shell. You can launch an agent from this shell.

```bash
orlactl kitten exec -t olive -- sh
```

If your connection drops, list the sessions for this kitten.

```bash
orlactl kitten sessions olive
```

Reconnect with the session ID from the list.

```bash
orlactl kitten attach olive SESSION_ID
```

## Migrate an existing Sprites application to Kittens

Check which [Sprites API](https://docs.fly.io/sprites/api) endpoints your application calls. With Orla you can create, list, inspect, and delete kittens over HTTP. You can also create, list, and restore filesystem checkpoints. If you use Fly’s filesystem endpoints, services, or TCP proxy, you’ll need to adapt those parts of your application before migrating.

In your application’s Sprites client configuration, replace the Fly base URL with the value of `ORLA_ADDR`. Supply `ORLA_KITTEN_TOKEN` as the bearer token. Keep the `/v1/sprites` request paths. To check the connection, list the kittens on your Orla deployment.

```bash
curl --fail --show-error --silent \
  -H "Authorization: Bearer $ORLA_KITTEN_TOKEN" \
  "$ORLA_ADDR/v1/sprites"
```

Create a fresh kitten on Orla. Deploy your agent code and dependencies there and copy over any application data you need. Start a new session and take a new checkpoint on Orla. Existing Fly sessions and checkpoint IDs belong to the original deployment.

Run a representative command through your application before switching traffic. To execute a command over WebSocket, use the [Sprites message format](https://docs.fly.io/sprites/api/websockets/execute-command). To reconnect to a running terminal, use the [session attachment protocol](https://docs.fly.io/sprites/api/websockets/attach-to-exec-session). Use a terminal session if your command needs input. Foreground commands return line-oriented text.

We test execution, terminal reattachment, and checkpoint restore with Fly’s Sprites Go SDK v0.2.2. If you use another client, exercise the same operations your application uses against a test kitten.

## Clean up

Delete the kitten and its checkpoints when you finish.

```bash
orlactl kitten rm olive
```

## Test a deployment

From an Orla checkout, run the integration test against a disposable deployment. Use an operator token for that deployment. The test creates a kitten, disconnects from a running shell, reattaches, restores a checkpoint, and deletes the kitten.

```bash
ORLA_KITTEN_TEST_URL="$ORLA_ADDR" go test -race ./internal/kittens -count=1 -run '^TestReconnectAndRestore$'
```
