# Migrating From Sprites

Suppose you already run the [inventory agent](example-kitten-local-model.md) in a Fly Sprite. You want to move its Python script and its last answer to Orla, then run the same task in a kitten. This example assumes both files are in `/home/sprite` on Fly. Substitute your paths if they differ.

You need the Fly CLI for Sprites (`sprite`), access to the source Sprite, and a managed Orla endpoint with file upload support. Set `ORLA_ADDR` and `ORLA_KITTEN_TOKEN` as described in the [Kittens guide](kittens.md). Before migrating another agent, check which [Sprites operations Orla supports](sprites-api.md).

## Copy the Agent and its Saved Answer

From an empty local directory, set the name of the existing Fly Sprite.

```bash
export SOURCE_SPRITE=olive
```

Download the agent script using Fly’s file read endpoint.

```bash
sprite api "/v1/sprites/$SOURCE_SPRITE/fs/read?path=/home/sprite/olive.py&workingDir=/home/sprite" -- --fail --silent --show-error --output olive.py
```

Download the agent’s last answer to a separate file.

```bash
sprite api "/v1/sprites/$SOURCE_SPRITE/fs/read?path=/home/sprite/answer.txt&workingDir=/home/sprite" -- --fail --silent --show-error --output answer.txt
```

Create a new kitten on Orla for the migration.

```bash
orlactl kitten create olive-migration
```

Set the destination URL for the kitten.

```bash
export KITTEN_URL="$ORLA_ADDR/v1/sprites/olive-migration"
```

Upload the script to the kitten. The bearer token belongs to your Orla deployment.

```bash
curl --fail-with-body -H "Authorization: Bearer $ORLA_KITTEN_TOKEN" \
  -X PUT --data-binary @olive.py "$KITTEN_URL/fs/write?workingDir=/tmp&path=olive.py"
```

Upload the saved answer to the same directory.

```bash
curl --fail-with-body -H "Authorization: Bearer $ORLA_KITTEN_TOKEN" \
  -X PUT --data-binary @answer.txt "$KITTEN_URL/fs/write?workingDir=/tmp&path=answer.txt"
```

Compare the saved answer with the copy on Fly before running the agent again. A successful comparison prints nothing.

```bash
orlactl kitten exec olive-migration -- cat /tmp/answer.txt | diff answer.txt -
```

## Run the Migrated Agent

Install the agent’s dependencies in the kitten.

```bash
orlactl kitten exec olive-migration -- python -m pip install 'pydantic-ai-slim[openai]'
```

Set `OLLAMA_BASE_URL` to a model endpoint reachable from the kitten. Use the same Qwen model as in the [local model example](example-kitten-local-model.md). Run the script from `/tmp` so it writes its next answer alongside the original.

```bash
orlactl kitten exec --env OLLAMA_BASE_URL olive-migration -- sh -c 'cd /tmp && python olive.py'
```

Expect the inventory tool to report 12 and 7 boxes. Check the new answer for a total of 19. Once you have verified the result, switch your application to the Orla server origin. For example, in a Go application using Fly’s SDK, change the client initialization. The SDK appends the API path to the origin.

```go
client := sprites.New(os.Getenv("ORLA_KITTEN_TOKEN"),
    sprites.WithBaseURL(os.Getenv("ORLA_ADDR")))
```

Start a new session on Orla. Fly checkpoint IDs and live sessions belong to the original Sprite.
