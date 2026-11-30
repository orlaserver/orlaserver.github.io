# Quickstart

Run a local model through Orla and inspect the resulting call. You need
Go 1.27.4 or later, an empty Postgres 14+ database, and
[Ollama](https://ollama.com/download). You can follow this guide without an
API key.

## Local Setup

Start Ollama. If you installed only the CLI, run the following command in
its own terminal.

```bash
ollama serve
```

Download Qwen3 4B for local inference. The model takes about 2.5 GB.

```bash
ollama pull qwen3:4b
```

Install the Orla daemon.

```bash
go install github.com/harvard-cns/orla/cmd/orla@latest
```

Install the CLI you will use to configure Orla.

```bash
go install github.com/harvard-cns/orla/cmd/orlactl@latest
```

Set the connection string for your empty database. Replace the credentials
and database name with your own.

```bash
export ORLA_DATABASE_URL='postgres://user:password@localhost:5432/orla?sslmode=disable'
```

Start the daemon. On first startup, Orla creates its tables in Postgres.
Leave the daemon running and use another terminal for the remaining commands.

```bash
orla serve
```

Check the daemon's readiness. Expect HTTP 200 once Orla can reach Postgres.

```bash
curl -i http://localhost:8081/readyz
```

## First Request

Register Qwen3 as a backend named `local-qwen`. Point `--endpoint` at
Ollama's local Chat Completions base URL. Set `--model` to the model ID
with the `ollama:` prefix.

```bash
orlactl backend create --name local-qwen --endpoint http://localhost:11434/v1 \
  --model ollama:qwen3:4b
```

A stage identifies the purpose of a call. Map the `answer` stage to the
backend you just registered.

```bash
orlactl stage map answer local-qwen
```

Send a Chat Completions request to Orla. Use `X-Orla-Stage` to select the
stage. With a saved mapping, you can use `orla` for the request's model field.
Expect a response with the backend name in `model` and a completion ID in `id`.

```bash
curl http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Orla-Stage: answer' \
  -d '{"model":"orla","messages":[{"role":"user","content":"Why do some plants store water in their stems?"}]}'
```

Inspect the calls for the `answer` stage. Look for the backend, latency, and
token counts in the most recent record.

```bash
curl http://localhost:8081/api/v1/stages/answer/completions
```

Try a tool-calling agent or connect a coding assistant using the
[agent examples](agent-examples.md).
