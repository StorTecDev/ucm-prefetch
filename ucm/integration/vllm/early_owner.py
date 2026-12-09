"""Single owner protocol on the existing control channel and job table.

Native allocation enforces physical capacity. Selected batches pass a shared-domain
safe-state eligibility check; no candidate-wide reservation or death recovery.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import time
import uuid

from .early_capacity import ExecutionWindow
from .early_control import BrokerState
from .early_errors import EarlyLookupUnavailable
from .early_mixed import CandidateIdentity, ProtectedCandidateOffer
from .early_topology import worker_count, worker_rank

log = logging.getLogger(__name__)
VERSION = 14


def worker_capability(connector):
    """Read the native object and this process's kernel identities after setup."""
    try:
        config = connector.store.config
        native = connector.store.domain_info()
        if not connector.launch_config.get("enable_early_owner", True):
            return {"reason": "owner explicitly disabled"}
        if not connector.is_mla or not config.get("share_buffer_enable"):
            return {"reason": "not native MLA shared L1"}
        if not native["backing"]:
            return {"reason": "unverified shared mapping"}
        cp_size = getattr(connector, "cp_worker_world_size", connector.cp_world_size)
        if cp_size != 1 and getattr(
            connector, "_early_cp_owner_supported", False
        ) is not True:
            return {"reason": "unverified CP consumer mapping"}
        if getattr(connector._vllm_config.parallel_config, "pipeline_parallel_size", 1) != 1:
            return {"reason": "PP consumer cohort is not supported by owner protocol"}
        shard, block = native["shard_bytes"], native["block_bytes"]
        logical_shard = native.get("consumer_shard_bytes", shard)
        logical_block = native.get("consumer_block_bytes", block)
        if (not shard or not block or block % shard or not logical_shard
                or logical_block % logical_shard
                or logical_shard != config["shard_size"] or logical_block != config["block_size"]):
            return {"reason": "native/config layout mismatch"}
        packed = config.get("posix_packed_layer_bytes")
        disk_block = native.get("disk_block_bytes", block)
        if packed is not None and (
            not config.get("cache_full_block_load")
            or len(packed) != logical_block // logical_shard
            or disk_block != sum(packed)
        ):
            return {"reason": "native/config packed layout mismatch"}
        if not disk_block or disk_block > logical_block:
            return {"reason": "invalid native disk block size"}
        full_block_l1 = bool(config.get("cache_full_block_l1", False))
        if native.get("full_block_l1", False) != full_block_l1:
            return {"reason": "native/config whole-block L1 mismatch"}
        if full_block_l1:
            if not config.get("cache_full_block_load") or shard != disk_block or block != disk_block:
                return {"reason": "invalid whole-block L1 physical geometry"}
        elif shard != logical_shard or block != logical_block:
            return {"reason": "native/config physical layer mismatch"}
        layers = list(connector.layer_ids) if connector.use_layerwise else [0]
        if (not layers or len(set(layers)) != len(layers) or min(layers) < 0
                or max(layers) >= logical_block // logical_shard):
            return {"reason": "unsupported consumer shard range"}
        model_len = connector._vllm_config.model_config.max_model_len
        if not isinstance(model_len, int) or model_len <= 0:
            return {"reason": "native maximum task range is not bounded"}
        # Bound queued lookup work, not memory reserved for hypothetical tasks.
        token_unit = min(connector.hash_block_size, connector.block_size)
        task_shards = (model_len + token_unit - 1) // token_unit
        if not connector.use_layerwise:
            task_shards *= logical_block // logical_shard
        # Actual object identity, physical host and namespace reachability.
        domain = [Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  os.readlink("/proc/self/ns/ipc"), os.readlink("/proc/self/ns/mnt"), native["backing"]]
        # Native workers have no scheduler _seed, and their own RequestHasher
        # includes the worker rank. MLA IDs arrive from the rank-0 scheduler
        # hasher, so fingerprint that same native identity once at handshake.
        from .ucm_connector import build_kv_hash_meta

        scheduler_hasher = type(connector.request_hasher)(
            build_kv_hash_meta(connector._vllm_config, 0)
        )
        full_block_load = bool(config.get("cache_full_block_load", False))
        writeback_headroom = 0
        if (config.get("cache_full_block_dump", False)
                and config.get("cache_dump_capacity_policy") == "wait"):
            physical_blocks = connector.kv_cache_layout.num_blocks
            if type(physical_blocks) is not int or physical_blocks <= 0:
                return {"reason": "writeback physical HBM span is not bounded"}
            # A live source generation cannot exceed the addressable HBM pages.
            # Replicated PCP normalizes cp_world_size to one; sharded PCP may
            # expose a distinct hash identity per rank and must retain that factor.
            hashes_per_page = (connector.block_size + token_unit - 1) // token_unit
            writeback_headroom = physical_blocks * hashes_per_page * connector.cp_world_size
            scheduler = connector._vllm_config.scheduler_config
            tokens = getattr(scheduler, "max_num_batched_tokens", None)
            sequences = getattr(scheduler, "max_num_seqs", None)
            if (connector.use_layerwise and connector.cp_world_size == 1
                    and connector.block_size == connector.hash_block_size
                    and getattr(scheduler, "async_scheduling", None) is False
                    and type(tokens) is int and tokens > 0
                    and type(sequences) is int and sequences > 0):
                # Synchronous layerwise finalization drains each step's sources.
                # Dispatch dumps only newly completed blocks: each sequence can
                # contribute one boundary-crossing block in addition to tokens/B.
                page = connector.block_size
                step_blocks = (tokens + min(sequences, tokens) * (page - 1)) // page
                writeback_headroom = min(writeback_headroom, step_blocks)
        layout = [connector.unique_id, native, config["tensor_size_list"], full_block_load, packed,
                  connector.use_layerwise, connector.hash_block_size, connector.blocks_per_chunk,
                  scheduler_hasher("UCM_HASH_SEED").hex(), connector.cp_world_size,
                  worker_count(connector)]
        return dict(version=VERSION, domain=json.dumps(domain),
                    layout=hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest(),
                    unique_id=str(connector.unique_id), native=native, layers=layers,
                    task_shards=task_shards, full_block_load=full_block_load, full_block_l1=full_block_l1,
                    writeback_headroom_blocks=writeback_headroom,
                    mixed_l1=(connector.launch_config.get("enable_early_mixed_batch", False) is True
                              and full_block_l1 and connector.use_layerwise),
                    max_jobs=int(connector.launch_config.get("early_owner_max_jobs", 4)),
                    max_candidates=int(connector.launch_config.get("early_owner_max_candidate_blocks", 0)),
                    dp=connector._vllm_config.parallel_config.data_parallel_index,
                    rank=worker_rank(connector),
                    ready=True, pid=os.getpid())
    except Exception as error:
        return {"reason": f"capability unavailable: {type(error).__name__}: {error}"}


class OwnerBroker(BrokerState):

    def __init__(
        self,
        send,
        tp_size,
        timeout=300,
        dp_size=1,
        max_waiting_jobs=256,
        max_waiting_candidate_blocks=65536,
        max_retries=1,
        retry_backoff_ms=100,
    ):
        super().__init__(send, tp_size, timeout)
        for name, value in (
            ("max_waiting_jobs", max_waiting_jobs),
            ("max_waiting_candidate_blocks", max_waiting_candidate_blocks),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"early_owner_{name} must be a positive integer")
        self.max_waiting_jobs = max_waiting_jobs
        self.max_waiting_candidate_blocks = max_waiting_candidate_blocks
        for name, value in (
            ("max_retries", max_retries),
            ("retry_backoff_ms", retry_backoff_ms),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"early_owner_{name} must be a nonnegative integer")
        self.max_retries = max_retries
        self.retry_backoff_ms = retry_backoff_ms
        self.admission_waiting = {}
        self.waiting_candidates = 0
        self.dp_size = dp_size
        self.capabilities, self.sessions, self.domains = {}, {}, {}
        self.cursor, self.last_sequence = {}, {}
        self.fenced = False
        self.fence_reason = None
        # READY may advance grants without changing other jobs' crossing predicates.
        # Other transitions invalidate a scan that deferred their ordered messages.
        self.ready_order_epoch = 0
        self.next_grant = 0

    def cohort(self):
        return set().union(*(self.workers(dp) for dp in range(self.dp_size)))

    def compatible(self, dp):
        if self.fenced:
            return None, "shared cohort fenced; restart with a fresh native L1"
        cohort = self.cohort()
        if not cohort.issubset(self.peers) or any(time.monotonic() - self.peers[p] > 60 for p in cohort if p in self.peers):
            if self.domains:
                self.poison("shared cohort no longer healthy")
            return None, "incomplete healthy control cohort"
        if not cohort.issubset(self.capabilities):
            return None, "incomplete native capability handshake"
        for peer in cohort:
            cap = self.capabilities[peer]
            if cap.get("version") != VERSION or not cap.get("ready"):
                return None, cap.get("reason", "worker not ready")
            if peer != f"w{cap.get('dp')}.{cap.get('rank')}" or cap.get("max_jobs", 0) < 1:
                return None, "invalid worker membership/capacity"
            if cap.get("task_shards", 0) <= 0:
                return None, "native maximum task range is not bounded"
        group = [self.capabilities[p] for p in sorted(self.workers(dp))]
        if len({(c["domain"], c["layout"]) for c in group}) != 1:
            return None, "DP consumers do not share one compatible native object"
        domain = group[0]["domain"]
        members = [p for p in cohort if self.capabilities[p]["domain"] == domain]
        if len({self.capabilities[p]["layout"] for p in members}) != 1:
            return None, "shared object has incompatible DP layouts"
        if any(j.get("running") and not j.get("owner") for j in self.jobs.values()):
            return None, "legacy reservations still belong to this cohort"
        if domain not in self.domains:
            native = group[0]["native"]
            slots = native["reservable_nodes"]
            physical_limit = slots * native["shard_bytes"]
            # READY prefetch pins need a future model step to be released, while
            # wait-policy writeback may block that step. Keep its bounded live
            # source generation outside their budget. Older writes can drain
            # independently; their temporary pins need no model progress.
            per_dp = {}
            for peer in members:
                cap = self.capabilities[peer]
                bound = cap.get("writeback_headroom_blocks", 0)
                if type(bound) is not int or bound < 0:
                    self.poison("invalid writeback progress bound")
                    return None, "invalid writeback progress bound"
                per_dp[cap["dp"]] = max(per_dp.get(cap["dp"], 0), bound)
            headroom = sum(per_dp.values())
            if headroom and headroom >= physical_limit // native["block_bytes"]:
                self.poison("physical L1 cannot cover the writeback progress bound")
                return None, "physical L1 cannot cover the writeback progress bound"
            limit = physical_limit - headroom * native["block_bytes"]
            # Submission window only. Actual allocation/pins enforce capacity,
            # including zero reservable slots; no per-worker capacity division.
            # Match the native window in physical read units; a full-block
            # submission cannot use a window sized for one layer.
            read_unit = "block_bytes" if group[0].get("full_block_load", False) else "shard_bytes"
            read_bytes = native.get("disk_block_bytes", native["block_bytes"]) if read_unit == "block_bytes" else native[read_unit]
            quota = 128 * read_bytes
            io = len(members) * quota
            self.domains[domain] = dict(execution=ExecutionWindow(limit // native["block_bytes"]), limit=limit, io_limit=io,
                                        io_quota=quota, members=members, owners={},
                                        writeback_headroom_blocks=headroom,
                                        physical_limit=physical_limit,
                                        native_load_headroom_bytes=(native["nodes"] - slots) * native["shard_bytes"])
            for peer in self.peers:
                self.send(peer, dict(op="domain_active"))
        return self.domains[domain], None

    def select_owner(self, candidates, dp):
        """Policy extension point: eligibility and accounting stay outside it."""
        order = sorted(self.workers(dp))
        start = self.cursor.get(dp, 0)
        for offset in range(len(order)):
            index = (start + offset) % len(order)
            if order[index] in candidates:
                self.cursor[dp] = (index + 1) % len(order)
                return order[index]
        return None

    def _leave_admission_wait(self, job):
        if self.admission_waiting.pop(job["key"], None) is not None:
            self.waiting_candidates -= len(job["blocks"])
            self.capacity_wait(job, "admission", False)
            job.pop("wait_reason", None)

    def _wait_for_owner(self, job, reason="owner_capacity"):
        if job["key"] in self.admission_waiting:
            job["wait_reason"] = reason
            return
        work = len(job["blocks"])
        if (
            len(self.admission_waiting) >= self.max_waiting_jobs
            or self.waiting_candidates + work > self.max_waiting_candidate_blocks
        ):
            self.fail(job, "owner_wait_queue_limits; native fallback")
            return
        self.admission_waiting[job["key"]] = job
        self.waiting_candidates += work
        job["wait_reason"] = reason
        self.capacity_wait(job, "admission", True)
        log.info(
            "UCM_EARLY admission_wait key=%s dp=%s candidates=%s queued=%s",
            job["key"],
            job["dp"],
            work,
            len(self.admission_waiting),
        )

    def _wake_admission(self):
        # Query cost is unknown before admission. Preserve age, but allow an
        # ineligible large request to yield to one that fits a released slot.
        waiting = sorted(
            self.admission_waiting.values(), key=lambda job: job["created"]
        )
        for job in waiting:
            self.dispatch(job, reconsider=True)

    def poll_timeout_ms(self):
        if self.fenced:
            return 1000
        deadlines = [
            job["retry_ready_at"]
            for job in self.admission_waiting.values()
            if job.get("wait_reason") == "retry_backoff"
        ]
        if not deadlines:
            return 1000
        return max(0, min(1000, math.ceil((min(deadlines) - time.monotonic()) * 1000)))

    def advance_retries(self, now):
        if self.fenced:
            return
        for job in sorted(self.admission_waiting.values(), key=lambda job: job["created"]):
            if job.get("wait_reason") == "retry_backoff" and job["retry_ready_at"] <= now:
                self.dispatch(job, reconsider=True)

    def _retry_after_drain(self, job):
        now = time.monotonic()
        job.update(
            status="PENDING", owner=None, domain=None, running=False,
            retiring=False, attempt_started=now, capacity_waits=set(),
            capacity_wait_since=None, capacity_wait_credit=0,
        )
        for name in (
            "execution_end", "storage_hit", "oversized", "hit",
            "capacity_truncated", "retire_started",
        ):
            job.pop(name, None)
        self._wait_for_owner(job, "retry_backoff")

    def _lookup_failed(self, job, reason):
        job["retry_pending"] = job.get("retry_count", 0) < self.max_retries
        job["fallback_after_drain"] = not job["retry_pending"]
        job["failure_reason"] = reason
        job["retry_ready_at"] = time.monotonic() + self.retry_backoff_ms / 1000
        self.retire(job, "lookup unavailable")
        log.info(
            "UCM_EARLY retry_drain key=%s attempt=%s retries=%s retry_pending=%s",
            job["key"], job["attempt"], job.get("retry_count", 0), job["retry_pending"],
        )

    def fail(self, job, reason):
        self._leave_admission_wait(job)
        job["retry_pending"] = job["fallback_after_drain"] = False
        super().fail(job, reason)

    def dispatch(self, job, *, reconsider=False):
        if job["status"] != "PENDING" or job.get("running"):
            return
        if job["key"] in self.admission_waiting and not reconsider:
            return
        if job.get("retry_pending") and time.monotonic() < job["retry_ready_at"]:
            return
        if not self.workers(job["dp"]).issubset(self.peers):
            return
        domain, reason = self.compatible(job["dp"])
        if domain is None:
            if self.fenced or job.get("attempt"):
                self.fail(job, reason)
                return
            log.info("UCM_EARLY owner_disabled key=%s dp=%s reason=%s", job["key"], job["dp"], reason)
            return super().dispatch(job)
        work = len(job["blocks"])
        candidates = []
        can_ever_fit = False
        for peer in self.workers(job["dp"]):
            load = domain["owners"].get(peer, dict(jobs=0, candidates=0))
            peer_cap = self.capabilities[peer]
            work_limit = peer_cap["max_candidates"] or peer_cap["max_jobs"] * peer_cap["task_shards"]
            can_ever_fit |= work <= work_limit
            if (
                load["jobs"] < peer_cap["max_jobs"]
                and load["candidates"] + work <= work_limit
                and peer in self.peers
            ):
                candidates.append(peer)
        owner = self.select_owner(candidates, job["dp"])
        if owner is None:
            if can_ever_fit:
                self._wait_for_owner(job)
            else:
                self.fail(job, "owner_request_limit; native fallback")
            return
        self._leave_admission_wait(job)
        if job.pop("retry_pending", False):
            job["retry_count"] = job.get("retry_count", 0) + 1
        load = domain["owners"].setdefault(owner, dict(jobs=0, candidates=0, assignments=0))
        load["jobs"] += 1
        load["candidates"] += work
        load["assignments"] += 1
        self.next_grant += 1
        job.update(owner=owner, attempt=uuid.uuid4().hex, grant=self.next_grant, running=True, domain=domain,
                   consumers=set(), terminal=set(), assigned_ns=time.monotonic_ns())
        job.update(attempt_started=time.monotonic(), capacity_waits=set(),
                   capacity_wait_since=None, capacity_wait_credit=0)
        job["execution_pending"] = {}
        job["execution_grants"] = {}
        domain["execution"].add(job["key"], job["blocks"])
        envelope = dict(key=job["key"], attempt=job["attempt"], grant=job["grant"], owner=owner, dp=job["dp"],
                        request=job.get("request"), candidate_blocks=work,
                        submitted_ns=job.get("submitted_ns"), io_quota=domain["io_quota"],
                        deferred=True, entered=job["created"])
        for peer in self.workers(job["dp"]):
            self.send(peer, dict(envelope, op="owner_reserve", blocks=job["blocks"]) if peer == owner
                      else dict(envelope, op="observe"))
        self.send(job["client"], dict(op="owner_assigned", key=job["key"],
                  owner=owner, attempt=job["attempt"], grant=job["grant"]))
        log.info("UCM_EARLY owner_assigned key=%s attempt=%s dp=%s owner=%s candidates=%s "
                 "physical_reservable_bytes=%s io_quota_bytes=%s io_limit_bytes=%s assignments=%s ns=%s "
                 "native_load_headroom_bytes=%s writeback_headroom_blocks=%s",
                 job["key"], job["attempt"], job["dp"], owner, work, domain["limit"],
                 domain["io_quota"], domain["io_limit"], load["assignments"], job["assigned_ns"],
                 domain["native_load_headroom_bytes"], domain["writeback_headroom_blocks"])

    def capacity_wait(self, job, token, waiting, now=None):
        now = time.monotonic() if now is None else now
        waits = job.setdefault("capacity_waits", set())
        if waiting:
            if not waits:
                job["capacity_wait_since"] = now
            waits.add(token)
        else:
            waits.discard(token)
            if not waits and job.get("capacity_wait_since") is not None:
                job["capacity_wait_credit"] = job.get("capacity_wait_credit", 0) + now - job["capacity_wait_since"]
                job["capacity_wait_since"] = None

    def pending_expired(self, job, now):
        # Resource waiting is not a lookup/I/O timeout. Heartbeats, native I/O
        # deadlines and domain fencing remain live while this clock is paused.
        paused = now - job["capacity_wait_since"] if job.get("capacity_wait_since") is not None else 0
        started = job.get("attempt_started", job["created"])
        return now - started - job.get("capacity_wait_credit", 0) - paused > self.timeout

    def advance_execution(self, domain):
        window = domain["execution"]
        for job in list(self.jobs.values()):
            if job.get("domain") is not domain or job.get("retiring"):
                continue
            for index, request in list(job["execution_pending"].items()):
                begin, count = request["begin"], request["count"]
                end = begin + count
                maximum = job.get("execution_end", len(job["blocks"]))
                # A too-large candidate bound is not a proven oversized hit.
                # Unpinned lookup is allowed to finish and narrow it first.
                if len(window.claims[job["key"]].maximum) > window.capacity:
                    reason = "unconfirmed_completion_bound"
                else:
                    reason = None
                if reason is not None:
                    if not request.get("wait_logged"):
                        log.info("UCM_EARLY execution_wait key=%s attempt=%s batch=%s reason=%s ns=%s",
                                 job["key"], job["attempt"], index, reason, time.monotonic_ns())
                        request["wait_logged"] = True
                    continue
                end = min(end, maximum)
                blocks = job["blocks"][begin:end]
                if not window.acquire(job["key"], blocks):
                    self.capacity_wait(job, ("eligibility", index), True)
                    if not request.get("wait_logged"):
                        log.info("UCM_EARLY execution_wait key=%s attempt=%s batch=%s "
                                 "reason=unsafe_partial_hold ns=%s",
                                 job["key"], job["attempt"], index, time.monotonic_ns())
                        request["wait_logged"] = True
                    continue
                self.capacity_wait(job, ("eligibility", index), False)
                reply = dict(op="execution_grant", key=job["key"], attempt=job["attempt"],
                             batch=index, count=max(0, end - begin), end=maximum,
                             exceptional=job.get("oversized", False), storage_hit=job.get("storage_hit"))
                job["execution_grants"][index] = reply
                job["execution_pending"].pop(index)
                self.send(job["owner"], reply)
                log.info("UCM_EARLY execution_grant key=%s attempt=%s owner=%s batch=%s "
                         "begin=%s count=%s protected_unique_blocks=%s capacity_blocks=%s eligibility_wait_ms=%.3f ns=%s",
                         job["key"], job["attempt"], job["owner"], index, begin,
                         reply["count"], window.used, window.capacity,
                         (time.monotonic_ns() - request["entered_ns"]) / 1e6, time.monotonic_ns())

    def execution_message(self, job, message):
        op = message["op"]
        if job.get("retiring") or job["status"] != "PENDING":
            return
        window = job["domain"]["execution"]
        if op == "lookup_complete":
            hit = message["hit"]
            if type(hit) is not int or not 0 <= hit <= len(job["blocks"]):
                self.poison("invalid lookup completion bound")
                return
            unique, end = set(), 0
            for block in job["blocks"][:hit]:
                if block not in unique and len(unique) == window.capacity:
                    break
                unique.add(block)
                end += 1
            job["storage_hit"] = hit
            job["execution_end"] = end
            job["oversized"] = end < hit
            window.narrow(job["key"], job["blocks"][:end])
        elif op == "execution_request":
            index, begin, count = message["batch"], message["begin"], message["count"]
            if any(type(v) is not int or v < 0 for v in (index, begin, count)) or begin + count > len(job["blocks"]):
                self.poison("invalid execution range")
                return
            if index in job["execution_grants"]:
                self.send(job["owner"], job["execution_grants"][index])
                return
            job["execution_pending"].setdefault(index, dict(message, entered_ns=time.monotonic_ns()))
        self.advance_execution(job["domain"])

    def mixed_offer(self, job, message):
        """Validate protocol predecessors without completing the execution claim."""
        if job.get("retiring") or job["status"] != "PENDING":
            return
        if not all(self.capabilities[p].get("mixed_l1") is True
                   for p in self.workers(job["dp"])):
            self.poison("mixed offer without cohort capability")
            return
        hit = message.get("hit")
        claim = job["domain"]["execution"].claims[job["key"]]
        if (message.get("grant") != job["grant"]
                or type(hit) is not int or hit <= 0
                or hit != job.get("storage_hit") or hit != job.get("execution_end")
                or job["execution_pending"]
                or not set(job["blocks"][:hit]) <= claim.held):
            self.poison("mixed offer lacks a complete granted prefix")
            return
        offer = ProtectedCandidateOffer(
            CandidateIdentity(job["key"], job["attempt"], job["grant"]),
            job["owner"], hit,
        )
        previous = job.get("mixed_offer")
        if previous is not None:
            if previous != offer:
                self.poison("mixed offer changed its protected prefix")
            return
        job["mixed_offer"] = offer
        self.send(job["client"], dict(op="mixed_offer", key=job["key"],
                  attempt=job["attempt"], grant=job["grant"], owner=job["owner"], hit=hit))

    def poison(self, reason):
        if self.fenced:
            return
        self.ready_order_epoch += 1
        self.fenced = True
        self.fence_reason = reason
        # Non-robust native locks/refcounts have no owner-death recovery. Never
        # authorize a new owner on this shared object.
        for peer in set(self.peers) | self.cohort():
            self.send(peer, dict(op="domain_lost", reason=reason))
        for job in self.jobs.values():
            job["status"] = "FAILED"
        log.error("UCM_EARLY domain_fenced reason=%s native_references_quarantined=true", reason)

    def retire(self, job, reason):
        if job.get("retiring"):
            return
        self.ready_order_epoch += 1
        job["retiring"] = True
        job["retire_started"] = time.monotonic()
        job["status"] = "CANCELLED"
        for peer in self.workers(job["dp"]):
            self.send(peer, dict(op="retire", key=job["key"], attempt=job["attempt"], reason=reason))

    def receive(self, peer, message, now=None):
        op = message["op"]
        if op != "owner_answer" or message.get("state") != "READY":
            self.ready_order_epoch += 1
        if self.fenced and op in ("hello", "job"):
            self.send(peer, dict(op="domain_lost", reason=self.fence_reason))
        if op == "domain_fault" and peer in self.cohort() and peer in self.sessions:
            self.poison(f"{peer}: {message.get('reason', 'unknown drain state')}")
            return
        if self.fenced and op not in ("hello", "ping"):
            return  # Never release shared references after fencing.
        if op in ("hello", "ping"):
            session = message.get("session")
            if session and peer in self.sessions and session != self.sessions[peer]:
                if self.domains:
                    self.poison("control participant incarnation changed")
            if session:
                self.sessions[peer] = session
            if "capability" in message:
                if self.domains and peer in self.capabilities and message["capability"] != self.capabilities[peer]:
                    self.poison("native capability changed after shared admission")
                self.capabilities[peer] = message["capability"]
            if op == "hello" and self.domains:
                self.send(peer, dict(op="domain_active"))
        if op == "job":
            if peer != f"s{message['dp']}" or not 0 <= message["dp"] < self.dp_size:
                return
            sequence = message.get("sequence")
            if sequence is not None:
                if sequence <= self.last_sequence.get(peer, -1):
                    return
                self.last_sequence[peer] = sequence
        job = self.jobs.get(message.get("key"))
        if job and job.get("owner"):
            self.peers[peer] = time.monotonic() if now is None else now
            if op in ("finish", "cancel", "handoff"):
                if peer != job["client"]:
                    return
                if op in ("finish", "cancel"):
                    job["retry_pending"] = job["fallback_after_drain"] = False
                    self.retire(job, op)
                return  # metadata carries the generation; submission is no acknowledgement
            if peer not in self.workers(job["dp"]) or message.get("attempt") != job["attempt"]:
                return
            if op == "resource_wait" and peer == job["owner"]:
                if (type(message.get("waiting")) is bool and type(message.get("batch")) is int
                        and message["batch"] in job["execution_grants"]):
                    self.capacity_wait(job, ("physical", message["batch"]), message["waiting"])
                return
            if op in ("execution_request", "lookup_complete") and peer == job["owner"]:
                self.execution_message(job, message)
                return
            if op == "mixed_offer" and peer == job["owner"]:
                self.mixed_offer(job, message)
                return
            if op == "owner_answer" and peer == job["owner"] and job["status"] == "PENDING":
                hit = message.get("hit")
                valid = (type(hit) is int and 0 <= hit <= len(job["blocks"])
                         and type(message.get("capacity_truncated")) is bool)
                if message["state"] != "READY" or not valid:
                    if (message["state"] == "FAILED"
                            and message.get("error_code") == EarlyLookupUnavailable.code
                            and not job["execution_grants"] and not job["execution_pending"]
                            and "storage_hit" not in job):
                        self._lookup_failed(job, message.get("reason"))
                    else:
                        self.send_result(job, "FAILED", reason=message.get("reason"))
                        self.retire(job, "owner failure")
                else:
                    job["domain"]["execution"].complete(job["key"])
                    job["status"], job["hit"] = "READY", hit
                    self.advance_execution(job["domain"])
                    job["capacity_truncated"] = message["capacity_truncated"]
                    log.info("UCM_EARLY ready key=%s attempt=%s dp=%s owner=%s total_hit_blocks=%s ns=%s",
                             job["key"], job["attempt"], job["dp"], job["owner"], message["hit"], time.monotonic_ns())
                    self.send(job["client"], dict(op="result", key=job["key"], state="READY", hit=message["hit"],
                                                  owner=job["owner"], attempt=job["attempt"], grant=job["grant"],
                                                  capacity_truncated=job["capacity_truncated"]))
            elif op == "consumed" and not job.get("retiring") and (
                    job["status"] == "READY" or job.get("mixed_offer") is not None):
                job["consumers"].add(peer)
                if job["consumers"] == self.workers(job["dp"]):
                    self.retire(job, "all native loads completed")
            elif op == "consumer_failed":
                self.poison("consumer failure did not prove native queue drain")
            elif op == "worker_retire":
                job["retry_pending"] = job["fallback_after_drain"] = False
                self.send_result(job, "FAILED", reason=message.get("reason", "worker shutdown"))
                self.retire(job, message.get("reason", "worker shutdown"))
            elif op == "quiesced" and job.get("retiring"):
                job["terminal"].add(peer)
                if job["terminal"] == self.workers(job["dp"]):
                    self.send(job["owner"], dict(op="release_owner", key=job["key"], attempt=job["attempt"]))
            elif op == "owner_drained" and peer == job["owner"] and job.get("retiring") and job["terminal"] == self.workers(job["dp"]):
                domain = job["domain"]
                load = domain["owners"][peer]
                load["jobs"] -= 1
                load["candidates"] -= len(job["blocks"])
                for consumer in self.workers(job["dp"]):
                    self.send(consumer, dict(op="forget", key=job["key"], attempt=job["attempt"]))
                log.info("UCM_EARLY owner_released key=%s attempt=%s dp=%s owner=%s "
                         "protection_ms=%.3f completed_read_bytes=%s "
                         "submitted_read_bytes=%s wasted_read_upper_bound_bytes=%s ns=%s",
                         job["key"], job["attempt"], job["dp"], peer,
                         (time.monotonic_ns() - job["assigned_ns"]) / 1e6,
                         message.get("read_bytes"), message.get("submitted_read_bytes"),
                         message.get("wasted_read_upper_bound_bytes"), time.monotonic_ns())
                domain["execution"].release(job["key"])
                if job.get("retry_pending"):
                    self._retry_after_drain(job)
                else:
                    if job.get("fallback_after_drain"):
                        self.send_result(job, "FAILED", reason=job.get("failure_reason"))
                    self.jobs.pop(job["key"])
                self.advance_execution(domain)
                self._wake_admission()
            return
        if op in ("mixed_offer", "owner_answer", "consumed", "quiesced", "owner_drained", "consumer_failed", "worker_retire"):
            return
        if op in ("finish", "cancel", "handoff") and job and job["client"] != peer:
            return
        if op in ("finish", "cancel") and job:
            self._leave_admission_wait(job)
        return super().receive(peer, message, now)

    def expire(self, now=None):
        now = time.monotonic() if now is None else now
        if self.domains and any(now - seen > 60 for seen in self.peers.values()):
            self.poison("participant heartbeat lost; death/refcount state unknown")
            return
        for job in list(self.jobs.values()):
            if job.get("retiring") and now - job["retire_started"] > self.timeout:
                self.poison("owner drain timeout; native reference state unknown")
                return
            if job.get("owner") and job["status"] == "PENDING" and self.pending_expired(job, now):
                self.send_result(job, "FAILED", reason="owner timeout")
                self.retire(job, "owner timeout")
        # Owner timeouts above are already retiring; a domain peer loss exits
        # through poison. Reuse all native broker loss/timeout behavior for
        # legacy jobs, including invalidating READY after a required peer loss.
        super().expire(now)
        self.advance_retries(now)
