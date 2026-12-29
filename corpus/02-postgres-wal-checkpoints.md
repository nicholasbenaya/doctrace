# PostgreSQL WAL Checkpoints and Logical Replication

PostgreSQL write-ahead logging ensures crash recovery and feeds downstream change-data-capture consumers when `wal_level=logical` is active. Setting `checkpoint_timeout` too low forces frequent full-page writes after every checkpoint, multiplying primary NVMe write amplification and saturating disk IOPS.

Tune `max_wal_size` to `8GB` and set `checkpoint_completion_target = 0.9` so background checkpointer flushes spread dirty buffer writes evenly across 90 percent of the checkpoint interval. Monitor `pg_stat_bgwriter` for `buffers_backend` spikes, which signal that client backends are performing synchronous eviction instead of the background writer.

When a logical replication slot lags because a consumer disconnects, retained WAL segments accumulate in `pg_wal` until disk capacity hits zero. Enforce `max_slot_wal_keep_size = 4096MB` so stale slots invalidate safely before starving the primary database.
