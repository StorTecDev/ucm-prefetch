# Early prefetch and mixed admission on Connector V2

This extension targets upstream `develop` at `74475e58`. It carries forward the request policy, observed HRRN work estimate and layer windows of `be829d4c`. All upstream Connector, Store, Transfer, Cache and Posix files remain unchanged. Use a fresh V2 cache namespace, especially when moving from a build with a different lookahead token encoding.

## Migrating from the feature branch

Use `ucm.integration.vllm.v2.early_adapter` with connector class `UCMConnector` on **all** scheduler and worker processes. The upstream `ucm.integration.vllm.v2.ucm_connector` entry point only runs stock V2. Keeping the old ordinary early module path there would silently omit the custom scheduling policy. The mixed scheduler class path is unchanged.

Start with [ucm.yaml](ucm.yaml). Its small capacities are for local checks. Choose a new storage directory accessible to all workers, and size the tiers for the model. Use YAML booleans. The following table assumes the new adapter and the default engine scheduler unless indicated.

| `use_prefetch` | `enable_early_prefetch` | Engine scheduler | Behavior |
| --- | --- | --- | --- |
| False | Either | Default | Upstream demand reads, no speculative prefetch |
| True (default) | False (default) | Default | Upstream V2 prefetch on a demand probe |
| True | True | Default | Early HRRN rounds and protected resident windows |
| True | True | MixedBatchScheduler | Early plus eligible same-step supplements |

Mixed requires both switches. A conflicting configuration raises an error before opening the Store. `use_layerwise` controls HBM load granularity independently. For full-attention layerwise loads, early submits the first layer for the batch and advances after each layer completes. Missing callbacks are drained before acknowledging the parent job. Bulk loads use the upstream worker and wait before forward. Other restore policies retain upstream worker order. In every mode HBM demand loads are issued only for scheduled work. A speculative SSD fill can still span steps. Native asynchronous offload and dump completion are unchanged.

### Launch

```sh
vllm serve "$MODEL" \
  --kv-transfer-config '{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.v2.early_adapter","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"UCM_CONFIG_FILE":"examples/early_prefetch_v2/ucm.yaml"}}' \
  --scheduler-cls ucm.integration.vllm.v2.mixed_scheduler.MixedBatchScheduler \
  --no-async-scheduling
```

Omit both scheduler options for ordinary early. To return to stock V2, remove the mixed scheduler, select the stock module, remove `enable_early_prefetch` and set the Store pipeline to `Cache|Posix`. Choose `use_prefetch` explicitly. For a complete rollback, stop the service and select the previous checkout and its matching runtime, configuration and cache namespace.

Use V2's `cache_prefetch_window_ratio` and `cache_load_exclusive_buffer_number` to control headroom. V1 broker and layout settings have no mapping here. Prefetch requires a lower tier and a positive native prefetch budget.

### Optional HRRN work observation

The default `Cache|Posix` works without an extra library. To reproduce the observed work estimate from `be829d4c`, build the optional [Store plugin](REPRODUCE.md#optional-lookup-observer) and set `store_pipeline: "Cache|LookupObserver|Posix"`. The observer forwards the same lower-tier lookup and exposes its result to the calling thread. It does not issue an additional read. Install the plugin on all processes before selecting this pipeline.

### Scope of protection

The adapter protects published L1 hits with V2 load windows. It uses the observer to identify resident keys within a mixed prefix, or checks individual keys before pinning when the observer is absent.

Use an isolated Posix directory without an external cleaner. This backend exposes no cooperative lease between lookup and prefetch admission. The adapter creates no file locks. Any future backend lease must pair reader acquisition with removal and release on that backend. Readability after PrepareLoad and coordination with eviction belong to the Store. An L1 pin does not prevent L2 deletion.

## Preparation and HRRN

1. The scheduler records arrivals. At the first demand probe or at metadata construction, it prepares waiting requests, including those outside the current compute budget. Mixed mode also prepares before the normal scheduling pass. All Store negotiation stays on the scheduler thread.
2. Highest response ratio next orders each new round by descending `1 + waiting_time / max(1, work)`. Earlier arrival and request ID break ties. With a valid observer result, work counts matched lower-tier shards still unpublished in L1. Outstanding windows alone earn no credit. Otherwise the estimate uses all offered shards. The admission pass considers the full matched prefix in first-seen order, independently of the work estimate.
3. For full-attention Cache and Posix, each offer is bounded by the remaining joint credit. A slot held by an unpublished demand fill may be visible only to the Store. After an empty or partial grant, early tries the unseen suffix with the credit left after actual grants. Each unique candidate is considered at most once per pass. The Store can still refuse a grant to preserve demand headroom. Previously admitted rounds keep their order while pending jobs allow backfill. Completion triggers a fresh lookup before attempting the remaining prefix. Zero acceptance leaves V2 demand loading available. A possible release reopens the opportunity for up to eight waiting attempts per step, after demand allocation. Refusal alone never starts another model step. Retries retain the original age and recheck the prefix. The demand probe uses the engine's actual HBM hit count.
4. Dispatch follows the frozen order even when the engine supplied an unordered set of scheduled request IDs. Several grants for one request travel together in metadata. Each keeps its own native job, accepted keys and Finish call until all expected ranks report completion. Failed prefetch follows V2 recomputation behavior. Cancellation before dispatch closes the unsubmitted window. After dispatch, completion receipts still own the release.

### Resident prefixes

A waiting request may lose an L1 hit before the engine grants HBM. For a full-attention Cache and Posix pipeline, with or without the observer, early pins published hits independently of pending reads. A partially resident offer revalidates its L1 subset before admission. Newly prefetched slots can be pinned after all expected receipts and publication. A pending shared fill must remain unpinned by this mechanism so its last producer can publish it. Each unique key with an early pin, an active prefetch or an early credit transferred to a demand LOAD consumes one joint credit. The joint budget uses the configured native prefetch ratio and aligned L1 slot count. Direct pins also respect demand headroom. The last holder returns the credit when its window closes. Every request still owns a separate native reference. This is an upper bound on additional holds, not a guarantee that V2 will accept every request.

At demand, a matching dispatch takes over the window. A shorter HBM-adjusted plan opens its own window first. Cancellation before dispatch, preemption and a full local hit return unused holds. If the prefix now requires lower-tier data, early retries through V2 prefetch and defers only on acceptance. Rejection leaves demand loading available. A worker receipt for a prefetch never closes a demand load. A later full HBM hit can bypass an outstanding fill without discarding the remaining rank receipts.

## Mixed admission

The opt-in UCM subclass delegates the scheduling loop and HBM allocation to vLLM. It temporarily sets aside pending prefetches and counts successful compute-token allocations in the current step. The normal pass retains all chosen requests. Once the ordinary queue is exhausted, the pending requests return to the real waiting queue.

If normal compute tokens use **strictly less than half** of the effective budget, the scheduler may supplement that same step. Each candidate must fit its entire remaining prefill. The threshold only opens the pass. vLLM still controls sequence limits, local prefix matching and HBM allocation. At 128 tokens, a normal 32-token request and a candidate needing another 48 tokens fit together. At 64 normal tokens the pass stays closed.

An eligible attempt must have a live unfailed prefetch and a matching prefix. The scheduler borrows a demand window from `PrepareLoad` before returning external tokens. The keys must match the dispatcher's shard-major plan. A rejected allocation, cancellation or failed planner returns the tentative window. A dispatched demand uses its own job ID and normal V2 rank receipts. A prefetch receipt cannot stand in for a load receipt.

Each worker submits the mixed candidates' first local layer before waiting for its real transfers. It submits subsequent layers in layer order only after this gate. A failed candidate is excluded from later submissions and reported through V2. Missing local transfer ranges cannot certify success. Subsequent consumption uses normal per-layer waits.

**Physical granularity matters.** V2 Cache fills a whole lower-tier slot. An in-flight fill is shared, including by demand loads. This implementation provides first-layer priority at the worker transfer boundary. It does not split a POSIX read into layer ranges, reprioritize in-flight storage requests, or permit access to incomplete slot contents. The first layer may therefore wait for a whole block. No throughput or TTFT gain is implied.

## Supported scope

Mixed mode targets vLLM 0.34's synchronous FCFS scheduler and full-attention, layerwise V2 layouts with failure policy `fail`. Unsupported modes such as asynchronous scheduling, pipeline parallelism, speculative decoding, replay windows, state or sliding-window restore policies, partial hash hits and incompatible prefill limits are rejected. Resumable requests and requests with encoder inputs or an explicit prefix limit cannot use tentative mixed admission. Keep the standard scheduler for early alone on other supported V2 layouts.

The adapter uses `MixedRequestMetadata` to mark the dispatch of a committed candidate. Consumers of regular upstream metadata should read `getattr(request, "mixed", False)`. Older and newer adapters must not share a running engine.

The adapter depends on the engine's queue and allocation hooks. Re-run [REPRODUCE.md](REPRODUCE.md) before adopting another engine revision. No vLLM source changes or external runtime patches are required.
