# Redis Cluster Slot Migration and Failover Behavior

Redis Cluster partitions the 16384 hash slots across primary shards using `CRC16(key) mod 16384`. During live resharding, keys in migrating slots return `-ASK` redirections to clients while stable moved slots return `-MOVED` responses until cluster topology maps refresh.

Multi-key operations such as `MGET` or Lua scripts fail with `CROSSSLOT Keys in request don't hash to the same slot` unless callers wrap the shared tenant prefix in curly brace hash tags like `{tenant:42}:session`. Keeping related keys on one slot avoids cross-node scatter-gather latency.

Under replica failover, set `min-replicas-to-write 1` and `min-replicas-max-lag 5` only when durability outweighs availability. Otherwise, partitioned primaries stop accepting writes within 5 seconds even before cluster quorum elects a successor.
