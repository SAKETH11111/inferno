# Speculative decoding step-trace analysis

This artifact enriches the A100 ngram speculative-decoding repro with response-level token evidence and the vLLM source locations that would need instrumentation for a per-step scheduler trace.

## Response-level evidence

- Comparable baseline/speculative pairs: `20`
- Divergent pairs: `20`
- Server-returned generated token IDs available: `False`
- First byte divergence values: `[27]`
- First retokenized output divergence values: `[9]`
- Representative token divergence: baseline ` provided` (`3897`), ngram ` has` (`702`)

The OpenAI completion response in this run returned `token_ids: null`, so generated token IDs in `spec_step_trace.json` are retokenized with the pinned Qwen tokenizer rather than taken directly from the server.

## Per-step speculative trace

Existing vLLM logs expose aggregate speculative counters. Parsed aggregate metric lines: `7`.

The instrumented rerun captured per-step scheduler rows in `evidence/spec_step_trace_events.jsonl`.

Answer to the requested question:

```text
yes
```

Reason:

```text
The per-step trace shows scheduled_spec_decode_tokens empty through the row that emitted the first divergent generated token.
```

Details:

- Requests checked in the per-step trace: `20`
- Requests with empty scheduled spec tokens through the first divergence: `20`
- First divergent output-token index: `9`
- Representative divergence row: decode iteration `367`, sampled token IDs `[702]`, scheduled spec tokens `[]`
- Representative first later non-empty scheduled row: decode iteration `375`, output token range `17-21`, scheduled spec tokens `[648, 819, 648, 819]`

This answers the narrow scheduler-token question. It does not prove root cause.

## Instrumentation path

I added `instrumentation/sitecustomize.py` as a narrow monkeypatch helper for a rerun inside the vLLM container. It wraps:

- `Scheduler.update_from_output`
- `Scheduler.update_draft_token_ids`
- `Scheduler.update_draft_token_ids_in_output`
- `NgramProposer.propose`

It writes JSONL events to `INFERNO_SPEC_TRACE_PATH`. The trace in this bundle was produced with that path on the A100 rerun.
