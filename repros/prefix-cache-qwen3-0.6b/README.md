# vLLM prefix-cache warmed-output repro

This bundle reproduces a deterministic prefix-cache warmed-output mismatch.

- Engine: `vllm`
- Model: `Qwen/Qwen3-0.6B`
- Docker image: `vllm/vllm-openai@sha256:9eff9734a30b6713a8566217d36f8277630fd2d31cec7f0a0292835901a23aa4`
- Related public issue: [https://github.com/vllm-project/vllm/issues/40896](https://github.com/vllm-project/vllm/issues/40896)
- GPU used for the reduced repro: `NVIDIA H100 80GB HBM3`
- Prompt length: `143`
- Prompt SHA-256: `daea92ac965f2a0852fc8e9e2b493377547f0abff79089c6cab19639b166a39b`
- `max_tokens`: `4`
- `temperature`: `0`
- `top_p`: `1`
- `seed`: `42`

## Run

```bash
docker compose up
```

In another terminal, after both `/v1/models` endpoints are ready:

```bash
python3 repro.py
```

`repro.py` exits with code `1` when the mismatch reproduces.

## Observed

- No prefix cache: `7577`
- Prefix cache first request: `7577`
- Prefix cache warmed request: `5777`

The expected invariant is that deterministic serving with the same model,
prompt, seed, and sampling parameters should not change solely because
prefix caching has warmed.

## Files

- `trace.json`: minimized Inferno trace
- `repro.py`: standalone repro script using only Python stdlib
- `docker-compose.yml`: two vLLM servers, prefix cache on/off
- `terminal_demo.txt`: captured repro script output
- `server_logs/`: vLLM logs from the confirming run, when available

## Scope

This is a pinned-stack repro. It is not a claim about all GPUs, all Qwen models,
or all vLLM prefix-cache configurations.
