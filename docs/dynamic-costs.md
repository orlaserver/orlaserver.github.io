# Dynamic Pricing

Configure a price endpoint when a backend's input or output price changes
over time. Return both rates in USD per million tokens. Orla polls the
endpoint and uses the latest valid rates to calculate completion costs.
Follow the [quickstart](quickstart.md) to register a backend.

Set the cost source on that backend. Replace `local-qwen` with its name and
use the URL of your price service.

```bash
curl -X PATCH http://localhost:8081/api/v1/backends/local-qwen \
  -H 'Content-Type: application/json' \
  -d '{"cost_source":"http://127.0.0.1:9090/"}'
```

The default polling interval is 60 seconds. Set `--refresh-interval` to
15 seconds if you want to see price changes sooner.

```bash
orlactl costs policy set --refresh-interval 15s
```

For a service that alternates between two prices, run the
[dynamic costs example](https://github.com/harvard-cns/orla/tree/main/examples/dynamic-costs).
