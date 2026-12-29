# Kubernetes Pod Eviction, QoS Classes, and OOMKill Recovery

When worker node memory drops below `memory.available<500Mi`, kubelet starts evicting pods ranked by Quality of Service class. `BestEffort` pods without resource requests or limits are evicted first, followed by `Burstable` workloads exceeding their memory request, while `Guaranteed` pods with equal requests and limits are protected longest.

Containers that breach their cgroup `memory.limit` receive kernel `SIGKILL` (`ExitCode 137`, reason `OOMKilled`) instead of graceful `SIGTERM`. Inspect `dmesg` or `kubectl describe pod` to separate node-pressure eviction from cgroup OOM termination.

Define explicit `PodDisruptionBudget` rules with `minAvailable: 2` for stateless API deployments so voluntary node drains never drop quorum below serving capacity.
