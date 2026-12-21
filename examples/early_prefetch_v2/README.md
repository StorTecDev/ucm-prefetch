# Early prefetch and mixed admission on Connector V2

This ports the request policy of K (`a590ba0f`) onto V2 (`e69ad397`). It uses the standard V2 assembler, key derivation, prefix lookup, store windows, worker transfers and all-rank completion protocol. No V1 broker or V1 cache files are needed. Use a new V2 cache namespace.

## Activation

Start with [ucm.yaml](ucm.yaml). The small capacities are for local checks. Set the storage root to an existing directory shared by every worker, and size both tiers for the model before serving. Paths in the example assume a common working directory.

| Requested behavior | Connector config | Engine scheduler |
| --- | --- | --- |
| Standard V2 | Omit `enable_early_prefetch` or set it to `false` | Default |
| Early | `enable_early_prefetch: true` | Default |
| Early with same-step mixed admission | Early and `use_layerwise: true` | Explicit `MixedBatchScheduler` |

Example arguments for mixed admission on the tested vLLM API follow. The first two arguments on the last two lines enable the optional scheduler and synchronous scheduling. Leave the scheduler selection out for early alone.

```sh
vllm serve "$MODEL" \
  --kv-transfer-config '{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.v2.ucm_connector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"UCM_CONFIG_FILE":"examples/early_prefetch_v2/ucm.yaml"}}' \
  --scheduler-cls ucm.integration.vllm.v2.mixed_scheduler.MixedBatchScheduler \
  --no-async-scheduling
```

Use V2's `cache_prefetch_window_ratio` and `cache_load_exclusive_buffer_number` to control prefetch headroom. V1 owner, socket, capacity and layout settings have no mapping in this adapter. Prefetch requires a lower tier and a positive native prefetch budget. The validated pipeline is `Cache|Posix`.

## Preparation and HRRN

1. The scheduler records arrivals. At the first demand probe or at metadata construction, it prepares waiting requests, including those outside the current compute budget. Mixed mode also prepares before the normal scheduling pass. All Store negotiation stays on the scheduler thread.
2. Highest response ratio next orders each new round by descending `1 + waiting_time / max(1, offered_shards)`. Earlier arrival and request ID break ties. Slots have the same negotiated byte size. V2 reports a lower-tier flag for the entire lookup, so the offered shard count is a conservative work estimate. It can exceed the actual missing shard count on partial hits. Exact V1 scores and service order are not guaranteed.
3. The store filters duplicates and resident keys and may grant a subset. Previously admitted rounds keep their order while pending jobs allow backfill. Completion triggers a fresh lookup before attempting the remaining prefix. Zero acceptance leaves V2 demand loading available. The demand probe uses the engine's actual HBM hit count.
4. Dispatch follows the frozen order even when the engine supplied an unordered set of scheduled request IDs. Native jobs retain their IDs until all expected ranks report completion. Failed prefetch follows V2 recomputation behavior. Cancellation before dispatch closes the unsubmitted window. After dispatch, completion receipts still own the release.

## Mixed admission

The opt-in UCM subclass delegates the scheduling loop and HBM allocation to vLLM. It temporarily sets aside pending prefetches and counts successful compute-token allocations in the current step. The normal pass retains all chosen requests. Once the ordinary queue is exhausted, the pending requests return to the real waiting queue.

If normal compute tokens use **strictly less than half** of the effective budget, the scheduler may supplement that same step. Each candidate must fit its entire remaining prefill. The threshold only opens the pass. vLLM still controls sequence limits, local prefix matching and HBM allocation. At 128 tokens, a normal 32-token request and a candidate needing another 48 tokens fit together. At 64 normal tokens the pass stays closed.

An eligible attempt must have a live unfailed prefetch and a matching prefix. The scheduler borrows a demand window from `PrepareLoad` before returning external tokens. The keys must match the dispatcher's shard-major plan. A rejected allocation, cancellation or failed planner returns the tentative window. A dispatched demand uses its own job ID and normal V2 rank receipts. A prefetch receipt cannot stand in for a load receipt.

Each worker submits the mixed candidates' first local layer before waiting for its real transfers. It submits subsequent layers in layer order only after this gate. A failed candidate is excluded from later submissions and reported through V2. Missing local transfer ranges cannot certify success. Subsequent consumption uses normal per-layer waits.

**Physical granularity matters.** V2 Cache fills a whole lower-tier slot. An in-flight fill is shared, including by demand loads. This implementation provides first-layer priority at the worker transfer boundary. It does not split a POSIX read into layer ranges, reprioritize in-flight storage requests, or permit access to incomplete slot contents. The first layer may therefore wait for a whole block. No throughput or TTFT gain is implied.

## Supported scope

Mixed mode targets vLLM 0.34's synchronous FCFS scheduler and full-attention, layerwise V2 layouts with failure policy `fail`. Unsupported modes such as asynchronous scheduling, pipeline parallelism, speculative decoding, replay windows, state or sliding-window restore policies, partial hash hits and incompatible prefill limits are rejected. Resumable requests and requests with encoder inputs or an explicit prefix limit cannot use tentative mixed admission. Keep the standard scheduler for early alone on other supported V2 layouts.

The adapter depends on the engine's queue and allocation hooks. Re-run [REPRODUCE.md](REPRODUCE.md) before adopting another engine revision. No vLLM source changes or external runtime patches are required.
