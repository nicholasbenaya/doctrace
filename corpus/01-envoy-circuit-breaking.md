# Envoy Upstream Circuit Breaking and Retry Budgets

Envoy proxies protect downstream services using two independent controls: circuit breakers on upstream clusters and retry budgets per route. When upstream latency spikes trigger `err_503_upstream_reset`, naive fixed retries amplify traffic by 3x and exhaust connection pools.

Configure `max_connections` and `max_pending_requests` inside the cluster circuit breaker threshold block, and pair them with a `retry_budget` of `20` percent active concurrency plus `min_concurrency: 3`. Envoy tracks pending requests atomically on each worker thread so overflow fails fast with header `x-envoy-overloaded: true` instead of queuing indefinitely.

During rolling deploys, enable `per_try_timeout: 150ms` and restrict `retry_on` to `connect-failure,refused-stream,reset`. Retrying non-idempotent POST endpoints on generic 500 responses causes duplicate mutations unless callers attach an explicit idempotency key.
