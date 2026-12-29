# Kafka Consumer Group Rebalance and Cooperative Assignment

Classic eager rebalancing in Apache Kafka revokes every partition across all consumers in a group whenever a single pod restarts, halting offset commits across the entire topic. Large stateful consumers suffer stop-the-world pauses while rebuilding local RocksDB caches.

Switch `partition.assignment.strategy` to `CooperativeStickyAssignor` so only the partitions moving between consumers are revoked during a rebalance. Healthy consumers continue polling and committing unaffected partitions without pausing stream throughput.

Keep `max.poll.interval.ms` above the worst-case batch processing window (for example `300000` ms) and decouple slow external I/O from the poll loop. If a worker misses `session.timeout.ms` (`45000` ms) or fails to call `poll()`, the group coordinator marks it dead and triggers a fresh generation epoch.
