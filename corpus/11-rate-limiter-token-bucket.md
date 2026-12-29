# Token Bucket Rate Limiting and High-Cardinality Key Eviction

Edge API gateways smooth short traffic bursts while capping sustained throughput using a Token Bucket limiter. Each client key holds a refillable token balance capped at `burst_capacity` and refilled continuously at `refill_rate` tokens per second, computed lazily from `now - last_refill_ts` without background timer ticks.

Under spoofed header or distributed IP scans, an unbounded hash map storing per-key bucket state leaks memory until the proxy OOMs. Enforce a bounded LRU or TTL eviction table (`max_keys: 100000`, `idle_ttl_secs: 300`) so inactive keys drop cleanly.

Return HTTP `429 Too Many Requests` with `Retry-After` and `X-RateLimit-Remaining` headers so well-behaved SDK clients back off instead of hammering closed connections.
