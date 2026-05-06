# Sprint 2 Matrix Report

Inferno now has a live correctness harness matrix for differential serving oracles. The current real GPU matrix uses the reduced Qwen prompt, pinned vLLM Docker digest, and manually launched vLLM endpoints.

## Status Counts

- `fail`: 2
- `pass`: 11
- `flaky`: 5

## Live GPU Cells

| Cell | Engine | Model | Hardware | Oracle | Status | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `h100_vllm_prefix_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `H100 SXM5 80GB` | `prefix_cache` | `fail` | No-prefix and prefix-cache cold output were `7577`; warmed prefix-cache output was `5777` in `3/3` comparisons. |
| `h100_vllm_stream_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `H100 SXM5 80GB` | `streaming_vs_nonstreaming` | `pass` | Streaming and non-streaming final text matched in `9/9` comparisons. |
| `a100_vllm_prefix_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `prefix_cache` | `pass` | Prefix-cache cold and warm outputs matched the no-prefix baseline in `3/3` comparisons. |
| `a100_vllm_stream_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `streaming_vs_nonstreaming` | `pass` | Streaming and non-streaming final text matched in `9/9` comparisons. |
| `h100_vllm_batch_invariance_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `H100 SXM5 80GB` | `batch_invariance` | `pass` | `VLLM_BATCH_INVARIANT=1`; target matched solo baseline in `24/24` comparisons. |
| `h100_vllm_structured_concurrency_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `H100 SXM5 80GB` | `structured_output` | `pass` | Structured JSON schema outputs validated in `80/80`; stream/nonstream matched in `8/8`. |
| `a100_vllm_spec_ngram_repeated_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `speculative_lossless` | `flaky` | Initial broad sweep had `5` mismatches and `19` matches. |
| `a100_vllm_spec_ngram_code_qwen3_0_6b` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `speculative_lossless` | `flaky` | Initial broad sweep had `2` mismatches and `8` matches. |
| `a100_vllm_spec_ngram_confirm_serving_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `speculative_lossless` | `fail` | Confirmed ngram speculative decoding differential in `20/20` comparisons. |
| `a100_vllm_spec_ngram_confirm_code_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A100-SXM4-40GB` | `speculative_lossless` | `pass` | Code-like prompt control matched in `20/20` comparisons. |
| `a10_vllm_spec_ngram_confirm_serving_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A10 24GB` | `speculative_lossless` | `flaky` | Serving prompt diverged on first comparison, then matched in `19/20`. |
| `a10_vllm_spec_ngram_confirm_code_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A10 24GB` | `speculative_lossless` | `pass` | Code-like prompt control matched in `20/20`. |
| `h100x2_vllm_spec_ngram_confirm_serving_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `2x H100 SXM5 80GB` | `speculative_lossless` | `flaky` | Serving prompt diverged on first comparison, then matched in `19/20`. |
| `h100x2_vllm_spec_ngram_confirm_code_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `2x H100 SXM5 80GB` | `speculative_lossless` | `pass` | Code-like prompt control matched in `20/20`. |
| `a10_vllm_spec_ngram_order_serving_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A10 24GB` | `speculative_lossless` | `pass` | After prior state, code-then-serving order matched in `20/20`. |
| `a10_vllm_spec_ngram_order_code_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `A10 24GB` | `speculative_lossless` | `pass` | Code-like prompt matched in `20/20`. |
| `h100x2_vllm_spec_ngram_order_serving_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `2x H100 SXM5 80GB` | `speculative_lossless` | `flaky` | Fresh code-then-serving order diverged on first comparison, then matched in `19/20`. |
| `h100x2_vllm_spec_ngram_order_code_prompt` | `vllm 0.20.1` | `Qwen/Qwen3-0.6B` | `2x H100 SXM5 80GB` | `speculative_lossless` | `pass` | Code-like prompt matched in `20/20`. |

## Run Artifacts

- H100 run: `runs/sprint2_live_h100_reduced_prompt/`
- A100 run: `runs/sprint2_live_a100_reduced_prompt/`
- Sprint 2 hunt matrix: `reports/sprint2_hunt_matrix.md`
- Speculative confirmation run: `runs/sprint2_confirm_a100_vllm_speculative/`
- Speculative cross-hardware report: `reports/sprint2_speculative_cross_hardware.md`
- Speculative repro bundle: `repros/vllm-spec-ngram-qwen3-0.6b-a100/`
- H100 generated report: `reports/sprint2_live_h100_reduced_prompt_matrix.md`
- A100 generated report: `reports/sprint2_live_a100_reduced_prompt_matrix.md`
- Local fake-server smoke matrix remains available under `runs/smoke_matrix_run/`.

Each live cell records `cell.json`, `requests.jsonl`, `responses.jsonl`, `environment.json`, `model_snapshot.json`, `nvidia-smi`, `nvidia-smi -q`, Docker inspect output, Docker info, root `/metrics` snapshots, and pulled server logs.

## Interpretation

This matrix now has two independent finding families: the H100-specific prefix-cache differential and an ngram speculative-decoding losslessness differential. The speculative signal is strongest on A100 (`20/20`) and appears as a colder/state-sensitive first-comparison mismatch on A10 and 2xH100 (`1/20`). Batch-invariance and structured-output concurrency produced controlled passes on H100.
