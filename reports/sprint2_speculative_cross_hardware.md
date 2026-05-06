# Speculative Decoding Cross-Hardware Follow-Up

Inferno reran the vLLM ngram speculative-lossless oracle on two additional Lambda GPUs after the A100 finding.

## Summary

| Run | Hardware | Prompt Order | Serving Prompt | Code Prompt | Interpretation |
| --- | --- | --- | --- | --- | --- |
| `sprint2_confirm_a100_vllm_speculative` | A100-SXM4-40GB | code first, then serving | `fail` `20/20` mismatches | `pass` `20/20` matches | Strongest confirmed finding. |
| `sprint2_confirm_a10_vllm_speculative` | A10 24GB | serving first, then code | `flaky` `1/20` mismatches | `pass` `20/20` matches | Cold/state-sensitive variant. |
| `sprint2_confirm_h100x2_vllm_speculative` | 2x H100 SXM5 80GB | serving first, then code | `flaky` `1/20` mismatches | `pass` `20/20` matches | Cold/state-sensitive variant. |
| `sprint2_confirm_a10_vllm_speculative_code_then_serving` | A10 24GB | code first, then serving after prior run | `pass` `20/20` matches | `pass` `20/20` matches | State converged after earlier serving run. |
| `sprint2_confirm_h100x2_vllm_speculative_code_then_serving_fresh` | 2x H100 SXM5 80GB | fresh containers, code first, then serving | `flaky` `1/20` mismatches | `pass` `20/20` matches | Fresh H100 still shows first-comparison differential, not A100-strength persistence. |

## Current Read

The finding is still a real independent oracle signal: ngram speculative decoding can change greedy output under controlled params. The persistence differs by hardware/server state:

- A100: repeated serving prompt diverged in all `20/20` confirmation comparisons.
- A10 and 2xH100: repeated serving prompt diverged on the first comparison of a fresh/state-sensitive run, then converged for the remaining `19/20`.
- Code prompt controls consistently passed in every follow-up run.

## Artifact Paths

- A100 confirmed bundle: `repros/vllm-spec-ngram-qwen3-0.6b-a100/`
- A10 first follow-up: `runs/sprint2_confirm_a10_vllm_speculative/`
- A10 order follow-up: `runs/sprint2_confirm_a10_vllm_speculative_code_then_serving/`
- H100x2 first follow-up: `runs/sprint2_confirm_h100x2_vllm_speculative/`
- H100x2 fresh order follow-up: `runs/sprint2_confirm_h100x2_vllm_speculative_code_then_serving_fresh/`

## Next Reduction Target

Reduce the request sequence, not only the prompt:

1. Fresh baseline/spec servers.
2. One repeated `serving` prompt request to baseline and ngram speculative.
3. Repeat until the smallest state/order sequence explains why A100 stays divergent while A10/H100 converge after the first comparison.
