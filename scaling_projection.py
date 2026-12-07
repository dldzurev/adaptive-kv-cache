"""
Sparse KV cache scaling projection.

Fit a simple analytical performance model against
our measured Apple Silicon inference benchmarks.

Assumptions:
    - Linear per-token processing cost.
    - Position-dependent causal attention cost.
    - Identical retained-token budgets.
    - Unchanged cache placement ratios.

These projections are NOT measured GPU benchmarks.
"""

MEASUREMENTS = [
    # Context, conventional latency, sparse latency (ms)
    (4096,  3349.10796,       3093.16433),
    (8192,  8952.056802,      7318.564396),
    (16384, 26527.45004175,   19397.71110375),
    (32768, 70679.79339575,   46263.88456250),
]


def measured_savings(head, sparse):
    return 1 - sparse / head


def predict(context, k):
    """
    Predict latency reduction using a combination
    of linear processing and quadratic attention.

    The 50% asymptote follows from our particular
    head/sparse placement configuration. It is
    not a universal limit for sparse caching.
    """
    return 0.5 * context / (context + k)


def fit(measurements):
    """
    Find the hardware-dependent parameter that
    minimizes squared prediction error.
    """

    def loss(k):
        return sum(
            (
                predict(n, k)
                - measured_savings(head, sparse)
            ) ** 2
            for n, head, sparse in measurements
        )

    # Simple one-dimensional parameter search.
    return min(
        range(100, 200000, 10),
        key=loss,
    )


def main():

    k = fit(MEASUREMENTS)

    print("====== CALIBRATED PERFORMANCE MODEL ======")
    print(f"Fitted hardware parameter: {k:,} tokens")

    print(
        f"\n{'Context':>10}"
        f"{'Reduction':>14}"
        f"{'Speedup':>12}"
        f"{'Evidence':>14}"
    )

    print("-" * 50)

    for n, head, sparse in MEASUREMENTS:

        saving = measured_savings(head, sparse)

        print(
            f"{n // 1024:>9}K"
            f"{saving:>13.2%}"
            f"{head / sparse:>11.3f}x"
            f"{'Measured':>14}"
        )

    for n in [65536, 131072, 262144]:

        saving = predict(n, k)

        print(
            f"{n // 1024:>9}K"
            f"{saving:>13.2%}"
            f"{1 / (1 - saving):>11.3f}x"
            f"{'Projected':>14}"
        )

    # Test whether smaller-context measurements
    # successfully predict our largest experiment.
    validation_k = fit(MEASUREMENTS[:-1])

    n, head, sparse = MEASUREMENTS[-1]

    actual = measured_savings(head, sparse)
    estimated = predict(n, validation_k)

    print("\n====== EXTRAPOLATION VALIDATION ======")

    print(f"Training contexts: 4K, 8K, 16K")
    print(f"Predicted 32K savings: {estimated:.2%}")
    print(f"Measured 32K savings:  {actual:.2%}")

    print(
        f"Prediction error: "
        f"{abs(actual - estimated) * 100:.2f} pp"
    )

    print(
        "\nProjections assume unchanged hardware "
        "behavior and cache placement."
    )

    print(
        "Memory limits, attention kernels, cache "
        "layout and thermal effects may invalidate "
        "long-context extrapolations."
    )


if __name__ == "__main__":
    main()