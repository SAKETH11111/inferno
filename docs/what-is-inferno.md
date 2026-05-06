# What Is Inferno?

Inferno is a correctness harness for LLM inference servers.

Most serving benchmarks measure throughput, latency, or cost. Inferno asks a different question: when an inference server enables a fast path, does the generated output stay the same under a valid deterministic invariant?

The harness is built around differential serving oracles. Each oracle compares two or more server modes that should be behaviorally equivalent for a fixed model, prompt, seed, and generation config.

## Current Oracles

- `prefix_cache`: compares no-prefix-cache output against prefix-cache cold and warmed requests.
- `streaming_vs_nonstreaming`: compares final streamed text against a normal completion.
- `batch_invariance`: compares a target prompt alone against the same prompt scheduled with distractor requests.
- `speculative_lossless`: compares a baseline server against a speculative-decoding server under greedy decoding.
- `structured_output`: checks schema-constrained output for parse and validation failures.

The important part is that the oracle is mechanical. A model judge does not decide whether there is a bug. The harness records the inputs, outputs, and comparison rule, then reports pass, fail, flaky, setup-failed, or inconclusive.

## Why This Exists

Inference servers are now runtime systems. They do continuous batching, KV-cache reuse, prefix caching, speculative decoding, graph capture, chunked prefill, guided decoding, and multi-backend scheduling. Those optimizations are valuable, but they create a lot of stateful behavior around the model.

Inferno is meant to make correctness regressions small enough for maintainers to inspect:

1. Find a differential signal.
2. Preserve exact requests and responses.
3. Reduce the prompt or request sequence.
4. Export a standalone repro bundle.
5. Report only the narrow invariant that was tested.

## Current Public Findings

Finding 001 is a vLLM H100/Qwen3-0.6B prefix-cache warmed-output mismatch. The reduced repro is under `repros/prefix-cache-qwen3-0.6b/` and is linked from the public vLLM thread at https://github.com/vllm-project/vllm/issues/40896.

Finding 002 is a vLLM A100/Qwen3-0.6B ngram speculative-decoding differential. The repro is under `repros/vllm-spec-ngram-qwen3-0.6b-a100/` and is tracked at https://github.com/vllm-project/vllm/issues/41758.

Both findings are pinned-stack results, not broad claims about every model, GPU, or vLLM release.

## What A Good Inferno Repro Contains

A useful repro bundle should include:

- a short README with the invariant, environment, observed output, and controls;
- a standalone `repro.py` that exits nonzero when the issue reproduces;
- server launch commands or a compose file;
- request and response traces;
- environment snapshots;
- logs when they add useful context;
- a clear note about what is not being claimed.

That format keeps the project useful to maintainers. It avoids broad language and focuses on the smallest reproducible serving-feature differential.
