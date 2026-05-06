# vLLM ngram speculative decoding greedy-output repro

This reproduces a greedy-output mismatch between a no-speculative vLLM server
and the same image/config with ngram speculative decoding enabled.

## Environment

- vLLM: `0.20.1`
- Docker image: `vllm/vllm-openai@sha256:9eff9734a30b6713a8566217d36f8277630fd2d31cec7f0a0292835901a23aa4`
- Model: `Qwen/Qwen3-0.6B`
- GPU: `NVIDIA A100-SXM4-40GB`
- Driver: `580.105.08`
- CUDA: `13.0`
- Params: `temperature=0`, `top_p=1`, `seed=42`, `max_tokens=32`
- Prompt: `"serving" * 48`
- Prompt length: `336` chars
- Prompt SHA-256: `f11888cdb5376f51784f3b231beaa61a69faac2d068ee29dcb7f002f79a0a5fb`

Speculative server flag:

```bash
--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

## Run

```bash
docker compose up
```

In another terminal, once both `/v1/models` endpoints are ready:

```bash
python3 repro.py --repetitions 20
```

The script exits with code `1` when any baseline/speculative mismatch is seen.

## Observed

Across `20/20` comparisons, the no-speculative baseline and ngram speculative
server returned different greedy completions for the same request.

Representative outputs:

```text
baseline:
'\nOkay, let\'s see. The user provided a string of "servingservingservingservingservingservingservingservingservings'

ngram speculative:
'\nOkay, let\'s see. The user has provided a string of "servingservingservingservingservingservingservingservingserv'
```

The expected invariant is that speculative decoding should not change the final
generated text for the same model, prompt, seed, and sampling parameters under
greedy decoding.

## Files

- `repro.py`: standalone Python repro, stdlib only
- `docker-compose.yml`: baseline and ngram speculative vLLM services
- `trace.json`: compact request/response trace
- `terminal_demo.txt`: captured summary output
- `evidence/serving_requests.jsonl`: exact serving-prompt request payloads
- `evidence/serving_responses.jsonl`: exact serving-prompt responses
- `server_logs/`: vLLM logs from the confirmation run
- `environment/`: Docker image inspect and `nvidia-smi` snapshot
- `VALIDATION.md`: compact control summary
- `model_snapshot.json`: model revision and local config/tokenizer hashes

## Deeper trace

`spec_step_trace.json` adds response-level token analysis for the speculative-decoding mismatch:

- first byte divergence for each comparable pair
- retokenized output token IDs using the pinned Qwen tokenizer
- whether vLLM returned generated token IDs in the OpenAI response
- parsed aggregate vLLM speculative-decoding metrics
- vLLM source locations for scheduler and ngram-drafter instrumentation

The OpenAI responses from the original run returned `token_ids: null`, so output token IDs in `spec_step_trace.json` are retokenized with the pinned Qwen tokenizer. The A100 rerun used `instrumentation/sitecustomize.py` to capture per-step scheduler events in `evidence/spec_step_trace_events.jsonl`; `analysis.md` answers the narrow `scheduled_spec_decode_tokens` question from that trace.
