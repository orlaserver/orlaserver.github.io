# Quickstart

Run Orla locally, register an inference backend, and send a request tagged
with an Orla stage. You need Go 1.27.4 or later, an empty Postgres 14+
database, and an OpenAI API key for the example.

## Local setup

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

Set your OpenAI API key in the shell where you will start Orla.

```bash
export OPENAI_API_KEY='replace-with-your-key'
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

## First request

Register an OpenAI Chat Completions backend. Use `--name` to set the name
you will use in Orla. Use `--endpoint` for the provider's base URL and
`--model` for its provider-prefixed model ID. Use `--api-key-env` to name
the key in the daemon's environment.

```bash
orlactl backend create --name gpt-4o --endpoint https://api.openai.com/v1 \
  --model openai:gpt-4o --api-key-env OPENAI_API_KEY
```

A stage identifies the purpose of a call. Map the `answer` stage to the
backend you just registered.

```bash
orlactl stage map answer gpt-4o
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
