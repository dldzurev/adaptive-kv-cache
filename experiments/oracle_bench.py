
"""
Future-aware prefix cache experiment.

Give our cache perfect knowledge of when each prefix
block will next be requested.

This is NOT a deployable algorithm. Its purpose is
to investigate whether better reuse prediction could
meaningfully improve our existing LRU baseline.
"""

import sys

from collections import defaultdict, deque

from simulator import (
    BLOCK_SIZE,
    Request,
    PrefixCache,
    load_requests,
    benchmark,
    estimate_prefill_work,
)


def build_future_index(requests):
    """
    Assign each unique prefix block a stable ID.

    Identical block contents at different positions
    or after different prefixes must remain distinct.

    Record every future request that uses each block.
    """

    prefix_ids = {}
    future = defaultdict(list)
    encoded = []

    for index, request in enumerate(requests):

        parent = -1
        path = []

        for block in request.blocks:

            key = (request.namespace, parent, block)

            if key not in prefix_ids:
                prefix_ids[key] = len(prefix_ids)

            block_id = prefix_ids[key]

            path.append(block_id)
            future[block_id].append(index)

            parent = block_id

        encoded.append(
            Request(
                timestamp=request.timestamp,
                namespace=request.namespace,
                input_tokens=request.input_tokens,
                blocks=tuple(path),
            )
        )

    return encoded, future


class OracleCache(PrefixCache):
    """
    Reuse our existing prefix trie and eviction logic.

    The only difference is how we rank candidates:
    evict the eligible block whose next access is
    furthest into the future.
    """

    def __init__(self, capacity, future):
        super().__init__(capacity, policy="lru")

        # Copy the access history so each benchmark
        # starts with an identical future index.
        self.future = {
            key: deque(indices)
            for key, indices in future.items()
        }

    def _priority(self, node):

        remaining = self.future[node.key]

        # Never needed again: highest eviction priority.
        if not remaining:
            return float("-inf")

        # Our heap evicts the lowest-scoring block.
        # Negate the next access index so distant
        # accesses are preferred for eviction.
        return -remaining[0]

    def access(self, request):

        # Remove the current request from the future.
        # The next remaining index is the next reuse.
        for block_id in request.blocks:

            remaining = self.future[block_id]

            assert remaining[0] == self.clock
            remaining.popleft()

        return super().access(request)


def benchmark_oracle(requests, future, capacity_tokens):

    cache = OracleCache(
        capacity_tokens // BLOCK_SIZE,
        future,
    )

    cached_tokens = 0
    total_tokens = 0
    prefill_work = 0.0

    for request in requests:

        hits = cache.access(request)

        cached_tokens += hits
        total_tokens += request.input_tokens

        prefill_work += estimate_prefill_work(
            request.input_tokens,
            hits,
        )

        assert cache.size <= cache.capacity

    return {
        "hit_rate": cached_tokens / total_tokens,
        "uncached_tokens": total_tokens - cached_tokens,
        "prefill_work": prefill_work,
    }


def self_test():
    """
    A small scenario where future knowledge should
    outperform recency-based eviction.
    """

    requests = [
        Request(i, ("test", "model"), 64, (block,))
        for i, block in enumerate([1, 2, 3, 1, 2])
    ]

    encoded, future = build_future_index(requests)

    lru = benchmark(encoded, 128)
    oracle = benchmark_oracle(encoded, future, 128)

    assert oracle["hit_rate"] > lru["hit_rate"]

    print("Oracle correctness test passed.")


def main():

    self_test()

    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "sample4.json"
    )

    requests = load_requests(
        path,
        single_model=True,
    )

    encoded, future = build_future_index(requests)

    print(f"\nRequests: {len(encoded):,}")
    print(f"Unique prefix blocks: {len(future):,}")

    print(
        f"\n{'Capacity':>12}"
        f"{'LRU':>12}"
        f"{'Oracle':>12}"
        f"{'Gain (pp)':>12}"
        f"{'Miss reduction':>18}"
    )

    print("-" * 66)

    for budget in [
        131072,
        262144,
        524288,
        1048576,
    ]:

        lru = benchmark(encoded, budget)

        oracle = benchmark_oracle(
            encoded,
            future,
            budget,
        )

        gain = (
            oracle["hit_rate"] - lru["hit_rate"]
        ) * 100

        reduction = (
            1 - oracle["uncached_tokens"]
            / lru["uncached_tokens"]
            if lru["uncached_tokens"]
            else 0.0
        )

        print(
            f"{budget:>12,}"
            f"{lru['hit_rate']:>11.2%} "
            f"{oracle['hit_rate']:>11.2%} "
            f"{gain:>+12.2f}"
            f"{reduction:>17.2%}"
        )


if __name__ == "__main__":
    main()
