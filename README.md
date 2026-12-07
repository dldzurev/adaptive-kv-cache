# Adaptive KV Cache

An exploration of KV-cache optimization for efficient
local LLM inference on consumer hardware.

Implements sparse KV-cache reconstruction through llama.cpp's
existing sequence-management API, without modifying the
inference engine or writing custom GPU kernels.

## Results

Qwen3 4B · Apple M4 Pro · Equal retained KV-token budgets

| Context | Prefix cache | Sparse cache | Latency reduction |
|---------|-------------:|-------------:|------------------:|
| 4K      | 3.35 s       | 3.09 s       | 7.64%             |
| 8K      | 8.95 s       | 7.32 s       | 18.25%            |
| 16K     | 26.53 s      | 19.40 s      | 26.88%            |
| 32K     | 70.68 s      | 46.26 s      | 34.54%            |

- Faster in all 14 paired performance trials.
- Zero observed logit differences in valid reconstruction tests.
- All six correctness checks passed, including deliberate stale KV reuse detection.

## Technical write-up

[Read the full research article](./manifesto.html)

The article covers the research process, implementation,
benchmarks, prior work, correctness validation and limitations.

These results measure controlled cache-reconstruction latency,
not end-to-end production inference performance.