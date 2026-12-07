
import argparse
import heapq
import itertools
import json
import time

from dataclasses import dataclass


BLOCK_SIZE = 64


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

class Node:
    __slots__ = (
        "key",
        "parent",
        "children",
        "last_used",
        "uid",
    )

    def __init__(self, key, parent, uid, timestamp):
        self.key = key
        self.parent = parent
        self.children = {}
        self.last_used = timestamp
        self.uid = uid


# --------------------------------------------------
# Prefix-aware LRU cache
# --------------------------------------------------

class PrefixCache:
    def __init__(self, capacity=None):
        # Capacity measured in 64-token blocks.
        # None represents unlimited capacity.
        self.capacity = capacity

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

    def _register_leaf(self, node):
        if self.capacity is not None and node.parent is not None:
            heapq.heappush(
                self.leaf_heap,
                (node.last_used, node.uid, node),
            )

    def _evict(self):
        while self.leaf_heap:
            timestamp, _, node = heapq.heappop(
                self.leaf_heap
            )

            # Ignore outdated heap entries.
            if node.parent is None:
                continue

            if node.children:
                continue

            if node.last_used != timestamp:
                continue

            # Never evict the active request's prefix.
            if node.last_used == self.clock:
                raise RuntimeError(
                    "No eligible eviction candidate"
                )

            parent = node.parent

            del parent.children[node.key]
            node.parent = None

            self.size -= 1
            self.evictions += 1

            # Removing a leaf may expose its parent.
            if not parent.children:
                self._register_leaf(parent)

            return

        raise RuntimeError("Cache eviction failed")

    def access(self, request):
        self.clock += 1

        namespace = request.namespace
        blocks = request.blocks

        if namespace not in self.roots:
            self.roots[namespace] = self._new_node(
                None, None
            )

        node = self.roots[namespace]

        if self.capacity is not None:
            blocks = blocks[:self.capacity]

        # Find the longest resident prefix.
        hits = 0

        for key in blocks:
            child = node.children.get(key)

            if child is None:
                break

            node = child
            node.last_used = self.clock
            hits += 1

        if not node.children:
            self._register_leaf(node)

        missing = len(blocks) - hits

        # Reclaim memory before inserting new blocks.
        if self.capacity is not None:
            while self.size + missing > self.capacity:
                self._evict()

        # Simulate computing and storing the missing KV.
        for i in range(hits, len(blocks)):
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


# --------------------------------------------------
# Benchmarking
# --------------------------------------------------

def benchmark(requests, capacity_tokens=None):
    capacity = (
        None
        if capacity_tokens is None
        else capacity_tokens // BLOCK_SIZE
    )

    cache = PrefixCache(capacity)

    total_tokens = 0
    cached_tokens = 0
    request_hits = 0

    start = time.perf_counter()

    for request in requests:
        hits = cache.access(request)

        total_tokens += request.input_tokens
        cached_tokens += hits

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
            if total_tokens
            else 0.0
        ),
        "request_hit_rate": (
            request_hits / len(requests)
            if requests
            else 0.0
        ),
        "peak_cached_tokens": cache.peak_size * BLOCK_SIZE,
        "evictions": cache.evictions,
        "runtime_seconds": elapsed,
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

    print("All correctness tests passed.")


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

if __name__ == "__main__":
    main()
