# Dynamic Stage Mapping

Use a stage mapping to assign a backend to a stage. To choose a backend
for each request, configure an external mapper. You can base the decision
on the request's tags or on current prices and queue lengths. Orla uses
the saved stage mapping as a fallback when it cannot use a mapper decision.

Register backends and create a stage using the [quickstart](quickstart.md).
Start the [example mapper](https://github.com/harvard-cns/orla/tree/main/examples/mapper_service)
to try a policy that selects the healthy backend with the lowest known
input price.

Set `--url` to the mapper's HTTP endpoint. Use `--timeout-ms` to cap
how long Orla waits for each decision.

```bash
orlactl stage mapper set --url http://127.0.0.1:8091/v1/map --timeout-ms 50
```

Disable the external mapper when you want to return to the saved mappings.

```bash
orlactl stage mapper disable
```

To build your own mapper, use the
[request and response format](https://github.com/harvard-cns/orla/blob/main/docs/proxy.md#dynamic-stage-mapper).
