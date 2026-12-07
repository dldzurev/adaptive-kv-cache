
"""
Real LLM prefill benchmark.

Unlike simulator.py, this script performs actual inference
on the M4 Pro GPU using our locally installed Qwen3 model.

We vary:
    1. The total length of the input prompt.
    2. How much of that prompt has already been cached.

The objective is to measure the actual cost of processing
uncached tokens at different context lengths.
"""

import json
import time
import uuid
import urllib.request

MODEL = "qwen3:4b"
URL = "http://127.0.0.1:11434/api/generate"

# Connect directly to localhost, without using proxies.
OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({})
)


def generate(prompt):
    """
    Send a prompt to the local inference engine.

    Generate only one output token because we are
    interested in input processing, not answer generation.
    """

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "raw": True,
        "keep_alive": "5m",
        "options": {
            "num_predict": 1,
            "num_ctx": 16384,
            "temperature": 0,
            "seed": 42,
        },
    }

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()

    with OPENER.open(request, timeout=180) as response:
        result = json.load(response)

    result["wall_time"] = time.perf_counter() - start

    return result


def make_lines(count):
    """
    Generate reproducible source-code-like text.

    This approximates the long code contexts commonly
    processed by coding agents.
    """

    return [
        f"record_{i} = calculate_value({i}, {i * 7})\n"
        for i in range(count)
    ]


def experiment(line_count, fraction):
    """
    First, optionally process a portion of the prompt.

    Then submit the complete prompt. The inference engine
    should reuse the KV states for the matching prefix.

    A unique identifier prevents previous experiments
    from accidentally sharing most of their cached state.
    """

    identifier = uuid.uuid4().hex
    header = f"{identifier}\n"

    lines = make_lines(line_count)

    full_prompt = header + "".join(lines)

    if fraction > 0:
        prefix_length = int(line_count * fraction)

        prefix = (
            header
            + "".join(lines[:prefix_length])
        )

        # Populate the real KV cache.
        generate(prefix)

    # Measure processing of the complete prompt.
    result = generate(full_prompt)

    return {
        "lines": line_count,
        "target_cached": fraction,
        "prompt_tokens": result["prompt_eval_count"],
        "cached_tokens": result.get(
            "prompt_eval_cached_count"
        ),
        "prefill_ms": (
            result["prompt_eval_duration"] / 1e6
        ),
        "load_ms": (
            result.get("load_duration", 0) / 1e6
        ),
        "wall_ms": result["wall_time"] * 1000,
    }


def main():

    # Load and warm up the model before benchmarking.
    print("Warming up model...")
    generate("The purpose of this request is warmup.")

    results = []

    print(
        f"\n{'Lines':>8}"
        f"{'Target reuse':>15}"
        f"{'Prompt tokens':>16}"
        f"{'Cached tokens':>16}"
        f"{'Prefill (ms)':>16}"
        f"{'Load (ms)':>14}"
    )

    print("-" * 85)

    for line_count in [64, 256, 512]:

        for fraction in [0.0, 0.5, 0.9]:

            result = experiment(line_count, fraction)
            results.append(result)

            cached = result["cached_tokens"]

            cached_label = (
                str(cached)
                if cached is not None
                else "N/A"
            )

            print(
                f"{line_count:>8}"
                f"{fraction:>14.0%} "
                f"{result['prompt_tokens']:>16}"
                f"{cached_label:>16}"
                f"{result['prefill_ms']:>16.2f}"
                f"{result['load_ms']:>14.2f}",
                flush=True,
            )

    # Save measurements for later analysis.
    with open("prefill_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved results to prefill_results.json")


if __name__ == "__main__":
    main()
