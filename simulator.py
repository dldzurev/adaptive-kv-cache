
import argparse
import heapq
import itertools
import json
import time
import math

from dataclasses import dataclass


BLOCK_SIZE = 64

# Number of future requests over which we estimate reuse.
REUSE_HORIZON = 8

# How strongly longer attention contexts influence estimated recomputation cost.
ATTENTION_SCALE = 32768

POLICIES = (
    "lru",
    "reuse",
    "cost",
    "combined",
)

# --------------------------------------------------
# AgentX trace loading
# --------------------------------------------------

@dataclass
class Request:
    timestamp: float
    namespace: tuple
    input_tokens: int
    blocks: tuple


def load_requests(path, single_model=False):
    requests = []

    with open(path, "r") as f:
        data = json.load(f)

    def visit(entries, trace_id):
        for entry in entries:

            # Subagents contain their own request streams.
            if entry.get("type") == "subagent":
                visit(entry["requests"], trace_id)
                continue

            n = int(entry["in"])
            hashes = entry["hash_ids"]

            full_blocks = n // BLOCK_SIZE

            if len(hashes) < full_blocks:
                raise ValueError(
                    f"Incomplete block data in trace {trace_id}"
                )

            model = (
                "shared-target"
                if single_model
                else entry["model"]
            )

            requests.append(
                Request(
                    timestamp=float(entry["t"]),
                    namespace=(trace_id, model),
                    input_tokens=n,
                    blocks=tuple(hashes[:full_blocks]),
                )
            )

    for item in data["rows"]:
        if item.get("truncated_cells"):
            raise ValueError("Dataset API returned truncated data")

        trace = item["row"]

        if trace["block_size"] != BLOCK_SIZE:
            raise ValueError("Unexpected block size")

        if trace["hash_id_scope"] != "local":
            raise ValueError("Unexpected hash scope")

        visit(trace["requests"], trace["id"])

    # Replay requests in timestamp order.
    requests.sort(key=lambda r: r.timestamp)

    return requests


# --------------------------------------------------
# Prefix trie
# --------------------------------------------------

# Each node represents the saved calculation for one 64-token block of a prompt.
# Track its position in the prompt and how frequently it has been reused.

class Node:
    __slots__ = (
        "key",
        "parent",
        "children",
        "last_used",
        "uid",
        "depth",
        "mean_gap",
    )

    def __init__(self, key, parent, uid, timestamp):
        self.key = key
        self.parent = parent
        self.children = {}
        self.last_used = timestamp
        self.uid = uid

        # Position of this block in the prefix tree.
        self.depth = (
            parent.depth + 1 if parent else 0
        )

        # Estimated number of requests between
        # successive accesses to this block.
        self.mean_gap = None
# --------------------------------------------------
# Prefix-aware LRU cache
# --------------------------------------------------

class PrefixCache:
    def __init__(
        self,
        capacity=None,
        policy="lru",
        admission_fraction=1.0,
    ):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")

        if not 0 < admission_fraction <= 1:
            raise ValueError("Invalid admission fraction")

        self.policy = policy
        self.capacity = capacity

        # Maximum fraction of the persistent cache
        # that one request is allowed to populate.
        self.admission_limit = (
            None
            if capacity is None
            else int(capacity * admission_fraction)
        )

        self.roots = {}
        self.size = 0
        self.peak_size = 0
        self.clock = 0

        self.evictions = 0
        self.leaf_heap = []
        self.ids = itertools.count()

    def _new_node(self, key, parent):
        return Node(
            key,
            parent,
            next(self.ids),
            self.clock,
        )

    # Store eligible eviction candidates in a heap for quick lowest priotiy retrieval
    def _register_leaf(self, node):

        if self.capacity is not None and node.parent is not None:
            heapq.heappush(
                self.leaf_heap,
                (
                    self._priority(node),
                    node.uid,
                    node.last_used,
                    node,
                ),
            )

    # Evict the least valuable eligible block.
    def _evict(self):

        protected = []

        try:
            while self.leaf_heap:

                entry = heapq.heappop(self.leaf_heap)

                _, _, timestamp, node = entry

                # Ignore stale or invalid heap entries.
                if node.parent is None:
                    continue

                if node.children:
                    continue

                if node.last_used != timestamp:
                    continue

                # Never evict a prefix that is currently being used by the active request.
                if node.last_used == self.clock:
                    protected.append(entry)
                    continue

                parent = node.parent

                del parent.children[node.key]
                node.parent = None

                self.size -= 1
                self.evictions += 1

                # Its parent may now be eligible for eviction.
                if not parent.children:
                    self._register_leaf(parent)

                return

            raise RuntimeError("No eligible eviction candidate")

        finally:

            # Restore temporarily protected candidates.
            for entry in protected:
                heapq.heappush(self.leaf_heap, entry)

    def access(self, request):
        """
        Simulate serving an LLM request and deciding
        which calculations to retain afterward.

        Cache lookup and cache admission are separate.
        We may compute an entire prompt without
        permanently retaining all of its KV states.
        """

        self.clock += 1

        namespace = request.namespace
        blocks = request.blocks

        if namespace not in self.roots:
            self.roots[namespace] = self._new_node(
                None, None
            )

        node = self.roots[namespace]

        # LOOKUP:
        # Reuse the longest available cached prefix.
        hits = 0

        for key in blocks:
            child = node.children.get(key)

            if child is None:
                break

            node = child

            if self.policy in ("reuse", "combined"):
                gap = self.clock - node.last_used

                if node.mean_gap is None:
                    node.mean_gap = gap
                else:
                    node.mean_gap = (
                        0.75 * node.mean_gap
                        + 0.25 * gap
                    )

            node.last_used = self.clock
            hits += 1

        if not node.children:
            self._register_leaf(node)

        # ADMISSION:
        # Decide how much of the request deserves
        # persistent storage after inference.
        admission_end = len(blocks)

        if self.admission_limit is not None:
            admission_end = min(
                admission_end,
                self.admission_limit,
            )

        # Existing cache hits remain usable even if
        # they exceed the current admission limit.
        missing = max(0, admission_end - hits)

        # EVICTION:
        # Free enough memory for admitted blocks only.
        if self.capacity is not None:
            while self.size + missing > self.capacity:
                self._evict()

        # INSERTION:
        # Retain selected newly computed KV states.
        for i in range(hits, hits + missing):
            key = blocks[i]
            child = self._new_node(key, node)

            node.children[key] = child
            node = child

            self.size += 1

        if missing:
            self._register_leaf(node)

        self.peak_size = max(
            self.peak_size,
            self.size,
        )

        return hits * BLOCK_SIZE

    # Predict whether a cached block will be needed again.
    # This uses the observed gap between previous requests.
    def _reuse_probability(self, node):
        if node.mean_gap is None:
            return 0.5

        gap = max(1.0, node.mean_gap)
        return 1.0 - math.exp(-REUSE_HORIZON / gap)

    # Estimate the cost of recomputing one missing block.
    # Later blocks generally require more attention work.
    def _recomputation_cost(self, node):
        position = (node.depth - 0.5) * BLOCK_SIZE - 0.5
        return 1.0 + position / ATTENTION_SCALE

    # Higher scores mean a block should be kept longer.
    def _priority(self, node):
        if self.policy == "lru":
            return node.last_used

        probability = (
            self._reuse_probability(node)
            if self.policy in ("reuse", "combined")
            else 1.0
        )

        cost = (
            self._recomputation_cost(node)
            if self.policy in ("cost", "combined")
            else 1.0
        )

        return node.last_used + REUSE_HORIZON * probability * cost


# Estimate the total prefill work for the uncached
# portion of a request. This is a standalone metric,
# not a method of the cache.
def estimate_prefill_work(input_tokens, cached_tokens):
    missing = input_tokens - cached_tokens

    position_sum = (
        missing * (cached_tokens + input_tokens - 1) / 2
    )

    return missing + position_sum / ATTENTION_SCALE
# --------------------------------------------------
# Benchmarking
# --------------------------------------------------

def benchmark(
    requests,
    capacity_tokens=None,
    policy="lru",
    admission_fraction=1.0,
):
    capacity = (
        None
        if capacity_tokens is None
        else capacity_tokens // BLOCK_SIZE
    )

    cache = PrefixCache(
        capacity,
        policy=policy,
        admission_fraction=admission_fraction,
    )

    total_tokens = 0
    cached_tokens = 0
    request_hits = 0
    prefill_work = 0.0

    start = time.perf_counter()

    for request in requests:
        hits = cache.access(request)

        total_tokens += request.input_tokens
        cached_tokens += hits

        # Track estimated work that the LLM would
        # need to perform after reusing cached states.
        prefill_work += estimate_prefill_work(
            request.input_tokens,
            hits,
        )

        if hits > 0:
            request_hits += 1

    elapsed = time.perf_counter() - start

    return {
        "requests": len(requests),
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "uncached_tokens": total_tokens - cached_tokens,
        "hit_rate": (
            cached_tokens / total_tokens
            if total_tokens else 0.0
        ),
        "request_hit_rate": (
            request_hits / len(requests)
            if requests else 0.0
        ),
        "peak_cached_tokens": cache.peak_size * BLOCK_SIZE,
        "evictions": cache.evictions,
        "runtime_seconds": elapsed,
        "prefill_work": prefill_work,
    }
# --------------------------------------------------
# Cache miss analysis
#
# Replay the same requests through two caches:
#   1. An unlimited cache that never forgets anything.
#   2. A realistic cache with limited memory.
#
# Comparing their results helps us identify how much
# improvement a smarter cache manager might achieve.
# --------------------------------------------------

def analyze_misses(requests, capacity_tokens):

    capacity = capacity_tokens // BLOCK_SIZE
    effective_capacity = capacity * BLOCK_SIZE

    unlimited = PrefixCache()
    limited = PrefixCache(capacity)

    compulsory = 0
    unavoidable_capacity = 0
    potentially_avoidable = 0
    actual_hits = 0
    total_tokens = 0

    for request in requests:

        # Best possible reuse without memory limitations.
        theoretical_hits = unlimited.access(request)

        # Actual reuse achieved by our LRU cache.
        hits = limited.access(request)

        # cannot retain a prefix larger than the entire available cache.
        bounded_hits = min(
            theoretical_hits,
            effective_capacity,
        )

        # New calculations we have never seen before.
        compulsory += (
            request.input_tokens - theoretical_hits
        )

        # Calculations that cannot fit in the cache.
        unavoidable_capacity += (
            theoretical_hits - bounded_hits
        )

        # Remaining gap between LRU and optimistic per-request upper bound.
        potentially_avoidable += (
            bounded_hits - hits
        )

        actual_hits += hits
        total_tokens += request.input_tokens

    # Ensure every input token is accounted for.
    assert (
        compulsory
        + unavoidable_capacity
        + potentially_avoidable
        + actual_hits
        == total_tokens
    )

    print(f"\nCache capacity: {effective_capacity:,} tokens")

    categories = {
        "Cache hits": actual_hits,
        "Compulsory misses": compulsory,
        "Unavoidable capacity misses": unavoidable_capacity,
        "Potentially avoidable misses": potentially_avoidable,
    }

    for name, count in categories.items():

        percentage = (
            count / total_tokens * 100
            if total_tokens
            else 0
        )

        print(
            f"  {name:<30}"
            f"{count:>14,} "
            f"({percentage:>6.2f}%)"
        )

    optimistic_ceiling = (
        (actual_hits + potentially_avoidable)
        / total_tokens
        if total_tokens
        else 0
    )

    print(
        f"  Capacity-adjusted upper bound: "
        f"{optimistic_ceiling:.2%}"
    )
# --------------------------------------------------
# Correctness tests
# --------------------------------------------------

def self_test():
    def req(blocks, session="a", model="m"):
        return Request(
            timestamp=0,
            namespace=(session, model),
            input_tokens=len(blocks) * BLOCK_SIZE,
            blocks=tuple(blocks),
        )

    # Exact prefix reuse.
    cache = PrefixCache()

    assert cache.access(req([1, 2, 3])) == 0
    assert cache.access(req([1, 2, 3, 4])) == 192
    assert cache.access(req([1, 2, 5])) == 128

    # Matching suffixes are not prefix hits.
    assert cache.access(req([9, 2, 3])) == 0

    # Different sessions and models cannot share KV.
    assert cache.access(req([1, 2, 3], "b")) == 0
    assert cache.access(req([1, 2, 3], "a", "n")) == 0

    # Capacity-constrained eviction.
    cache = PrefixCache(capacity=2)

    assert cache.access(req([1, 2])) == 0
    assert cache.access(req([1, 3])) == 64
    assert cache.size == 2
    assert cache.access(req([1, 2])) == 64
    assert cache.size == 2
    assert cache.evictions == 2

    # Request larger than the cache.
    cache = PrefixCache(capacity=2)

    assert cache.access(req([1, 2, 3, 4])) == 0
    assert cache.access(req([1, 2, 3, 4])) == 128
    assert cache.size == 2

    # Zero-capacity cache.
    cache = PrefixCache(capacity=0)

    assert cache.access(req([1, 2])) == 0
    assert cache.size == 0
    # Admission control should prevent one request
    # from consuming the entire persistent cache.
    cache = PrefixCache(
        capacity=4,
        admission_fraction=0.5,
    )

    assert cache.access(req([1, 2, 3, 4])) == 0
    assert cache.size == 2

    assert cache.access(req([1, 2, 3, 4])) == 128
    assert cache.size == 2
    print("All correctness tests passed.")


# Compare eviction and admission strategies under
# identical workloads and memory constraints.

def compare_policies(requests):

    configurations = [
        ("lru",       "lru",      1.00),
        ("reuse",     "reuse",    1.00),
        ("cost",      "cost",     1.00),
        ("combined",  "combined", 1.00),
        ("lru-cap75", "lru",      0.75),
        ("lru-cap50", "lru",      0.50),
    ]

    for budget in [131072, 262144, 524288]:

        print(f"\nCache capacity: {budget:,} tokens")

        print(
            f"{'Policy':<12}"
            f"{'Hit rate':>12}"
            f"{'Gain (pp)':>12}"
            f"{'Miss reduction':>18}"
            f"{'Work reduction':>18}"
            f"{'Time (s)':>12}"
        )

        print("-" * 84)

        baseline = benchmark(requests, budget)

        for name, policy, fraction in configurations:

            result = (
                baseline
                if name == "lru"
                else benchmark(
                    requests,
                    budget,
                    policy,
                    fraction,
                )
            )

            gain = (
                result["hit_rate"]
                - baseline["hit_rate"]
            ) * 100

            miss_reduction = (
                1 - result["uncached_tokens"]
                / baseline["uncached_tokens"]
                if baseline["uncached_tokens"]
                else 0.0
            )

            work_reduction = (
                1 - result["prefill_work"]
                / baseline["prefill_work"]
                if baseline["prefill_work"]
                else 0.0
            )

            print(
                f"{name:<12}"
                f"{result['hit_rate']:>11.2%} "
                f"{gain:>+12.2f}"
                f"{miss_reduction:>17.2%} "
                f"{work_reduction:>17.2%} "
                f"{result['runtime_seconds']:>12.3f}"
            )

# --------------------------------------------------
# Entry point
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "dataset",
        nargs="?",
        default="sample4.json",
    )

    parser.add_argument(
        "--single-model",
        action="store_true",
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    self_test()

    if args.self_test:
        return

    requests = load_requests(
        args.dataset,
        single_model=args.single_model,
    )

    if not requests:
        raise ValueError("No requests loaded")

    total = sum(r.input_tokens for r in requests)

    print(f"\nRequests: {len(requests):,}")
    print(f"Input tokens: {total:,}")
    print(f"Block size: {BLOCK_SIZE}")

    budgets = [
        None,
        32768,
        65536,
        131072,
        262144,
        524288,
        1048576,
    ]

    print()
    print(
        f"{'Capacity':>12}"
        f"{'Hit rate':>12}"
        f"{'Miss tokens':>16}"
        f"{'Evictions':>14}"
        f"{'Time (s)':>12}"
    )

    print("-" * 66)

    ceiling = None

    for budget in budgets:
        result = benchmark(requests, budget)

        if budget is None:
            ceiling = result["cached_tokens"]

        label = (
            "Unlimited"
            if budget is None
            else f"{budget:,}"
        )

        print(
            f"{label:>12}"
            f"{result['hit_rate']:>11.2%} "
            f"{result['uncached_tokens']:>16,}"
            f"{result['evictions']:>14,}"
            f"{result['runtime_seconds']:>12.3f}"
        )

        if budget is not None:
            lost_hits = ceiling - result["cached_tokens"]

            print(
                f"  Capacity-induced lost hits: "
                f"{lost_hits:,} tokens"
            )
    # Determine where smarter eviction could help.
    print("\n--- CACHE MISS ANALYSIS ---")

    for budget in [131072, 262144, 524288]:
        analyze_misses(requests, budget)
    print("\n--- EVICTION POLICY COMPARISON ---")
    compare_policies(requests)

if __name__ == "__main__":
    main()
