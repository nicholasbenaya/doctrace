# Transactional Outbox Pattern and PostgreSQL Skip Locked Workers

Dual-writing to a primary database and an external message broker risks partial failure: if the process crashes after committing the order row but before publishing to Kafka or a webhook sink, downstream consumers silently miss events. Writing the domain row and an `outbox_events` record inside the same ACID database transaction eliminates split-brain state.

Concurrent relay workers claim pending rows without lock contention using `SELECT ... FOR UPDATE OF e SKIP LOCKED LIMIT 32` paired with a monotonic `lock_token` and `lease_until` timestamp. If a worker crashes mid-delivery, expired leases return to `PENDING` automatically without blocking healthy peers.

Downstream webhook receivers must deduplicate deliveries via an `Idempotency-Key` header because at-least-once outbox relays retry whenever network timeouts obscure a committed sink response.
