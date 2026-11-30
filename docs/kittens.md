# Kittens

Kittens are fungible workers for agents. You run an agent in a Linux sandbox on your own infrastructure. If you replace the worker, you can restore the agent’s saved disk state and restart it under the same kitten name. Orla Kittens is an open-source alternative to [Fly.io’s Sprites](https://fly.io/sprites/).

In the proposed worker pool, four agents share three slots. Luna, Olive, and Cleo run while Hazel waits. To give Hazel a turn, save Olive’s state and stop it. Start Hazel in the same slot using Hazel’s own checkpoint. Luna and Cleo keep running.

![Three occupied slots in both turns. Hazel takes Olive’s place in slot 2, and Olive’s saved state appears under Stored Checkpoints.](kitten-checkpoint.png)

An operator with direct access to OpenSandbox can make this swap manually. Set `OPEN_SANDBOX_DOMAIN` and leave `ORLA_KITTEN_TOKEN` unset to use the direct-worker CLI. Save Olive’s checkpoint ID and wait for `checkpoint-status` to report `Ready` before removing her sandbox. Later, use `orlactl kitten create olive --snapshot "$checkpoint"` to recover her files.

Through the managed Orla API, deleting Olive also deletes her checkpoints. Orla has no setting to limit the pool to three running kittens or to select which kitten gives up a slot.

## Connect to Orla

Ask your operator for the Orla endpoint and a kitten access token. Set `ORLA_ADDR` to the endpoint and `ORLA_KITTEN_TOKEN` to the token in your shell. Anyone with this token can manage all kittens on the endpoint. Use a separate deployment for each trust boundary.

Install the CLI from the same revision as your Orla server.

```bash
go install github.com/harvard-cns/orla/cmd/orlactl@main
```

Operators need PostgreSQL and an [OpenSandbox worker](https://github.com/alibaba/OpenSandbox/tree/main/server) with PTY and snapshot support. On the Orla server, set `ORLA_KITTEN_TOKEN`, `OPEN_SANDBOX_DOMAIN`, `OPEN_SANDBOX_PROTOCOL`, and the worker credential `OPEN_SANDBOX_API_KEY`. Use HTTPS for remote connections. Keep worker credentials on the server.

## Create a Kitten

Create a kitten named `olive`. The default image includes Python 3.12. Use the name in later commands.

```bash
orlactl kitten create olive
```

## Checkpoint and Restore

Request a checkpoint after your agent finishes writing its files. Save the ID in your local shell.

```bash
snapshot=$(orlactl kitten checkpoint olive)
```

Restore the saved files under the same kitten name. Restoring replaces the running environment and ends its processes.

```bash
orlactl kitten restore olive "$snapshot"
```

## Reconnect to a Running Program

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

## Migrate an Existing Sprites Application to Kittens

To move an existing agent, follow [Migrating From Sprites](example-migrate-sprites.md). Check your client’s operations against the [Sprites API support reference](https://github.com/harvard-cns/orla/blob/main/docs/kittens.md#sprites-api-support).

## Clean Up

Delete the kitten and its checkpoints when you finish.

```bash
orlactl kitten rm olive
```

## Test a Deployment

From an Orla checkout, run the integration test against a disposable deployment. Use an operator token for that deployment. The test creates a kitten, disconnects from a running shell, reattaches, restores a checkpoint, and deletes the kitten.

```bash
ORLA_KITTEN_TEST_URL="$ORLA_ADDR" go test -race ./internal/kittens -count=1 -run '^TestReconnectAndRestore$'
```
