# Sprites API Support

Use this reference to check whether an existing Sprites client can run against a managed Orla endpoint. Set the client’s base URL to the Orla server origin. Send `Authorization: Bearer <ORLA_KITTEN_TOKEN>` with every request, including the WebSocket handshake. The token grants access to all kittens on that deployment.

## Kittens

- `POST /v1/sprites` creates a named kitten. Send a JSON object such as `{"name":"olive"}`. You can also supply `image` and `environment`. Expect HTTP 201 on success or 409 if the name is taken.
- `GET /v1/sprites` lists kittens. Use `?prefix=oli` to filter by name.
- `GET /v1/sprites/{name}` returns the kitten’s identity and creation time.
- `DELETE /v1/sprites/{name}` deletes the sandbox and its checkpoints. Expect HTTP 204 on success.

## Commands and Sessions

Connect to `/v1/sprites/{name}/exec` over WebSocket. Repeat the `cmd` query parameter for the program and each argument. For example, `?cmd=cat&cmd=/tmp/answer.txt` reads a file as command output. Foreground commands return line-oriented stdout and stderr plus an exit code. Use file download for binary output. Request a terminal with `tty=true` when you need stdin.

Use HTTP `GET /v1/sprites/{name}/exec` to list sessions. Reattach over WebSocket at `/v1/sprites/{name}/exec/{session}`. Orla also accepts `HEAD /v1/sprites/{name}/exec` as an authenticated endpoint probe. For the wire format, see Fly’s [exec messages](https://docs.fly.io/sprites/api/websockets/execute-command) and [session attachment protocol](https://docs.fly.io/sprites/api/websockets/attach-to-exec-session).

## Files

- `PUT /v1/sprites/{name}/fs/write` uploads the raw request body. Supply `path` and use `workingDir` to resolve a relative path. Set `mkdir=true` to create missing parent directories. The Go SDK spelling `mkdirParents=true` also works. Set `mode` to an octal permission such as `0600`. The default is `0644`.
- `GET /v1/sprites/{name}/fs/read` downloads raw bytes using the same path parameters. Send a `Range` header for a partial download. A successful range request returns HTTP 206 and a `Content-Range` header.

## Checkpoints

- `POST /v1/sprites/{name}/checkpoint` saves the filesystem. You can send a JSON object with a `comment`. Read the checkpoint ID from the response message’s `data` field.
- `GET /v1/sprites/{name}/checkpoints` lists saved checkpoints, newest first.
- `GET /v1/sprites/{name}/checkpoints/{id}` returns the checkpoint ID, creation time, and comment.
- `POST /v1/sprites/{name}/checkpoints/{id}/restore` replaces the current sandbox under the same kitten name. Restart the agent from its saved files after restore. Running processes and terminal sessions end.

## Compatibility Limits

Orla does not implement HTTP POST exec, session termination, the control WebSocket, or filesystem operations beyond read and write. Applications that use Fly-hosted URLs, TCP forwarding, services, network policies, or automatic wake from idle need changes before migration. Fly session and checkpoint IDs belong to the source deployment.

We test the supported client operations with Fly’s Sprites Go SDK v0.2.2 against an OpenSandbox worker. For a worked migration, see [Migrating From Sprites](example-migrate-sprites.md). For Fly’s full endpoint list, see the [Sprites API reference](https://docs.fly.io/sprites/api).
