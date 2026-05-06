# Inferno

Inferno is a correctness harness for LLM inference servers.

It checks whether serving optimizations change model outputs when they should be transparent. The current harness covers differential serving oracles for prefix caching, batching, streaming, structured outputs, and speculative decoding.

This repository contains the harness, smoke tests, public matrix reports, and two minimized vLLM repro bundles.

## Findings

### Finding 001: vLLM prefix-cache warmed-output mismatch

- Engine: `vLLM 0.20.1`
- Model: `Qwen/Qwen3-0.6B`
- Hardware: `NVIDIA H100 80GB HBM3`
- Feature: prefix caching
- Public thread: https://github.com/vllm-project/vllm/issues/40896
- Bundle: `repros/prefix-cache-qwen3-0.6b/`

The minimized prompt produces:

```text
no prefix cache:      '7577'
prefix cache cold:    '7577'
prefix cache warmed:  '5777'
```

### Finding 002: vLLM ngram speculative-decoding differential

- Engine: `vLLM 0.20.1`
- Model: `Qwen/Qwen3-0.6B`
- Hardware: `NVIDIA A100-SXM4-40GB`
- Feature: ngram speculative decoding
- Public issue: https://github.com/vllm-project/vllm/issues/41758
- Bundle: `repros/vllm-spec-ngram-qwen3-0.6b-a100/`

The repro compares a no-speculative baseline server against the same pinned vLLM image with:

```bash
--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

Across the captured confirmation run, the serving prompt diverged in `20/20` comparable greedy-output pairs. The bundle also includes a per-step trace artifact and a short analysis of the first divergence.

## Scope

These are narrow pinned-stack findings. They are not claims about all hardware, all models, or all vLLM configurations. The useful invariant is smaller and easier to check:

> With the same model, prompt, seed, and greedy sampling parameters, a serving optimization that is meant to be lossless should not change the final generated text.

Inferno records request payloads, responses, environment snapshots, and oracle summaries so a failure can be replayed or reduced without relying on memory.

## Quickstart

Install dependencies with `uv`:

```bash
uv sync
```

Run local smoke tests:

```bash
python3 -m compileall src tests
uv run python tests/smoke_cli.py
```

Summarize the included matrix report inputs after running your own matrix cells:

```bash
uv run python -m inferno matrix summarize runs/sprint2 --out reports/sprint2_matrix.md
```

Replay the prefix-cache repro once the two vLLM services from its compose file are up:

```bash
cd repros/prefix-cache-qwen3-0.6b
docker compose up
python3 repro.py
```

Replay the speculative-decoding repro once both services are up:

```bash
cd repros/vllm-spec-ngram-qwen3-0.6b-a100
docker compose up
python3 repro.py --repetitions 20
```

Both repro scripts exit nonzero when the recorded invariant violation reproduces.

## Reports

- `reports/sprint2_matrix.md`: cross-oracle matrix summary.
- `reports/sprint2_speculative_cross_hardware.md`: follow-up matrix for the speculative-decoding signal.
- `docs/what-is-inferno.md`: project framing and oracle design notes.

## Repository Layout

```text
src/inferno/                         harness code
tests/                               local fake-server smoke tests
docs/                                project notes
reports/                             public matrix reports
repros/prefix-cache-qwen3-0.6b/      Finding 001 bundle
repros/vllm-spec-ngram-qwen3-0.6b-a100/  Finding 002 bundle
```
