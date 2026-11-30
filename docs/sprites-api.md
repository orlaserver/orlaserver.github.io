# Sprites API Support

Use this reference to check whether an existing Sprites client can run against a managed Orla endpoint. Set the client’s base URL to the Orla server origin. Send `Authorization: Bearer <ORLA_KITTEN_TOKEN>` with every request, including the WebSocket handshake. The token grants access to all kittens on that deployment.

For direct HTTP and WebSocket clients, you can replace the `/v1/sprites` prefix in every path below with `/v1/kittens`. Both prefixes use the same token and address the same kittens, sessions, and checkpoints. When using Fly’s SDK, pass the server origin as the base URL. The SDK appends `/v1/sprites` itself.

## Kittens

Create a kitten. Send a JSON body such as `{"name":"olive"}`. Optionally supply `image` and `environment`. Expect 201 on success or 409 if the name is taken. [Fly’s create a sprite reference](https://docs.fly.io/sprites/api/sprites/create-a-sprite).

```http
POST /v1/sprites
```

List kittens. Add `?prefix=oli` to filter by name. [Fly’s list sprites reference](https://docs.fly.io/sprites/api/sprites/list-sprites).

```http
GET /v1/sprites
```

Look up a kitten’s identity and creation time. [Fly’s get a sprite reference](https://docs.fly.io/sprites/api/sprites/get-a-sprite).

```http
GET /v1/sprites/{name}
```

Delete the sandbox and its checkpoints. Expect 204 on success. [Fly’s delete a sprite reference](https://docs.fly.io/sprites/api/sprites/delete-a-sprite).

```http
DELETE /v1/sprites/{name}
```

## Commands and Sessions

Open a WebSocket connection to execute a command. Repeat `cmd` for the program and each argument. Set `tty=true` for interactive input. For foreground commands, read line-oriented stdout, stderr, and the exit code. Use file download for binary output. [Fly’s execute command reference](https://docs.fly.io/sprites/api/websockets/execute-command).

```http
GET /v1/sprites/{name}/exec
```

List sessions with a regular HTTP request to the same path. [Fly’s list exec sessions reference](https://docs.fly.io/sprites/api/exec/list-exec-sessions).

```http
GET /v1/sprites/{name}/exec
```

Reconnect to a terminal session over WebSocket using its session ID. [Fly’s attach to exec session reference](https://docs.fly.io/sprites/api/websockets/attach-to-exec-session).

```http
GET /v1/sprites/{name}/exec/{session}
```

Probe the managed Orla exec endpoint with your bearer token. Use the kitten lookup endpoint to check whether a particular kitten exists.

```http
HEAD /v1/sprites/{name}/exec
```

## Files

Upload raw bytes. Set `path` to the destination and `workingDir` to the base for relative paths. Use `mkdir=true` or `mkdirParents=true` to create missing parents. Set `mode` for octal permissions. The default is `0644`. [Fly’s write file reference](https://docs.fly.io/sprites/api/filesystem/write-file).

```http
PUT /v1/sprites/{name}/fs/write
```

Download raw bytes using the same path parameters. Send a `Range` header for a partial download. Expect 206 and a `Content-Range` header on success. [Fly’s read file reference](https://docs.fly.io/sprites/api/filesystem/read-file).

```http
GET /v1/sprites/{name}/fs/read
```

## Checkpoints

Save the filesystem. To label the checkpoint, include a `comment` in the JSON body. Read the ID from the response message’s `data` field. [Fly’s create checkpoint reference](https://docs.fly.io/sprites/api/checkpoints/create-checkpoint).

```http
POST /v1/sprites/{name}/checkpoint
```

List saved checkpoints, newest first. [Fly’s list checkpoints reference](https://docs.fly.io/sprites/api/checkpoints/list-checkpoints).

```http
GET /v1/sprites/{name}/checkpoints
```

Read the ID, creation time, and comment for one checkpoint. [Fly’s get checkpoint reference](https://docs.fly.io/sprites/api/checkpoints/get-checkpoint).

```http
GET /v1/sprites/{name}/checkpoints/{id}
```

Replace the sandbox under the same kitten name. Running processes and terminal sessions end. Restart the agent from its saved files. [Fly’s restore checkpoint reference](https://docs.fly.io/sprites/api/checkpoints/restore-checkpoint).

```http
POST /v1/sprites/{name}/checkpoints/{id}/restore
```

## Compatibility Limits

Orla does not implement HTTP POST exec, session termination, the control WebSocket, or filesystem operations beyond read and write. Applications that use Fly-hosted URLs, TCP forwarding, services, network policies, or automatic wake from idle need changes before migration. Fly session and checkpoint IDs belong to the source deployment.

With Fly’s Python SDK v0.7.2, we verified filesystem reads on both endpoints. Its default non-TTY command client requests stdin even for output-only commands. Orla rejects that request.

We test the supported client operations with Fly’s Sprites Go SDK v0.2.2 against an OpenSandbox worker. For a worked migration, see [Migrating From Sprites](example-migrate-sprites.md). For Fly’s full endpoint list, see the [Sprites API reference](https://docs.fly.io/sprites/api).
