# Custom scheduling

By default, requests waiting for a backend start in arrival order. You can
configure a scheduling service to choose the next request when a slot opens.
For example, you can give urgent requests priority over other queued work.

Start Orla using the [quickstart](quickstart.md). For a runnable service,
use the [priority scheduler example](https://github.com/harvard-cns/orla/tree/main/examples/scheduler_service).

Set `--url` to the scheduling endpoint. The policy applies to all
backend queues.

```bash
orlactl scheduler policy set --url http://127.0.0.1:8090/v1/schedule/next
```

To observe the policy, send more concurrent requests than a backend can
handle at once. Set `X-Orla-Tag-Priority` to an integer on each request.
The example selects the highest priority among waiting requests and uses
arrival order to break ties.

Restore first-come, first-served scheduling.

```bash
orlactl scheduler policy disable
```

To implement a different policy, use the
[scheduling service contract](https://github.com/harvard-cns/orla/blob/main/docs/scheduling-service.md).
