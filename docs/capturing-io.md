# Request and Response Capture

Enable capture to inspect the requests and responses for a stage. In a
two-stage agent, you can compare the output of one stage with the input
to the next. Start with a configured backend and stage in the
[quickstart](quickstart.md).

Turn on capture for the `answer` stage before you send a request.

```bash
orlactl stage capture answer on
```

Send a request on the `answer` stage. Set `X-Orla-Workflow-Run` to a run ID
you can use to look up the captured content. Reuse that ID on related calls.

```bash
curl http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Orla-Stage: answer' \
  -H 'X-Orla-Workflow-Run: capture-demo' \
  -d '{"model":"orla","messages":[{"role":"user","content":"What is a solar eclipse?"}]}'
```

Read the capture by run ID. Each record includes the stage, completion ID,
request body, and response content. If the record is missing immediately
after the call, retry after a moment.

```bash
curl http://localhost:8081/api/v1/workflows/capture-demo/completions
```

Turn off capture when you finish. Restrict access to captured content and
set a retention period for it.

```bash
orlactl stage capture answer off
```

To see capture across two stages, run the
[stage capture example](https://github.com/harvard-cns/orla/tree/main/examples/capture-io).
