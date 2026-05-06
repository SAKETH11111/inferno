"""Optional vLLM per-step speculative-decoding trace monkeypatch.

Mount this file's directory into the vLLM container and put it on PYTHONPATH:

  -v "$PWD/instrumentation:/inferno_instrumentation"
  -e PYTHONPATH=/inferno_instrumentation
  -e INFERNO_SPEC_TRACE_PATH=/tmp/inferno_spec_step_trace.jsonl

The patch writes JSONL events. It is intentionally narrow and best-effort; if a
vLLM internal signature changes, it records a patch_error event instead of
changing serving behavior.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


TRACE_PATH = Path(os.environ.get("INFERNO_SPEC_TRACE_PATH", "/tmp/inferno_spec_step_trace.jsonl"))
LOCK = threading.Lock()
STEP = 0


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return repr(value)


def _write(event):
    event["time"] = time.time()
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK:
        with TRACE_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def _install():
    global STEP
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.spec_decode.ngram_proposer import NgramProposer

    original_update = Scheduler.update_from_output
    original_update_drafts = Scheduler.update_draft_token_ids
    original_update_drafts_in_output = Scheduler.update_draft_token_ids_in_output
    original_ngram_propose = NgramProposer.propose

    def update_from_output(self, scheduler_output, model_runner_output):
        global STEP
        with LOCK:
            STEP += 1
            step = STEP
        sampled = getattr(model_runner_output, "sampled_token_ids", None)
        req_to_index = getattr(model_runner_output, "req_id_to_index", {}) or {}
        scheduled = getattr(scheduler_output, "scheduled_spec_decode_tokens", {}) or {}
        num_scheduled = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
        rows = []
        for req_id, count in num_scheduled.items():
            req_index = req_to_index.get(req_id)
            generated = sampled[req_index] if sampled is not None and req_index is not None else []
            if hasattr(generated, "tolist"):
                generated = generated.tolist()
            spec_tokens = scheduled.get(req_id)
            accepted = None
            if spec_tokens and generated:
                accepted = len(generated) - 1
            rows.append(
                {
                    "req_id": req_id,
                    "num_scheduled_tokens": count,
                    "sampled_token_ids": _jsonable(generated),
                    "scheduled_spec_decode_tokens": _jsonable(spec_tokens),
                    "accepted_token_count": accepted,
                    "spec_decode_metadata_active": bool(spec_tokens),
                }
            )
        _write({"event": "scheduler.update_from_output.before", "decode_iteration": step, "rows": rows})
        return original_update(self, scheduler_output, model_runner_output)

    def update_draft_token_ids(self, draft_token_ids):
        _write(
            {
                "event": "scheduler.update_draft_token_ids.before",
                "req_ids": _jsonable(getattr(draft_token_ids, "req_ids", None)),
                "ngram_draft_token_ids": _jsonable(getattr(draft_token_ids, "draft_token_ids", None)),
            }
        )
        return original_update_drafts(self, draft_token_ids)

    def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
        result = original_update_drafts_in_output(self, draft_token_ids, scheduler_output)
        _write(
            {
                "event": "scheduler.update_draft_token_ids_in_output.after",
                "req_ids": _jsonable(getattr(draft_token_ids, "req_ids", None)),
                "ngram_draft_token_ids": _jsonable(getattr(draft_token_ids, "draft_token_ids", None)),
                "scheduled_spec_decode_tokens": _jsonable(
                    getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
                ),
                "num_invalid_spec_tokens": _jsonable(getattr(scheduler_output, "num_invalid_spec_tokens", None)),
            }
        )
        return result

    def ngram_propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
        draft_ids = original_ngram_propose(self, sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings)
        _write(
            {
                "event": "ngram.propose.after",
                "sampled_token_ids": _jsonable(sampled_token_ids),
                "num_tokens_no_spec": _jsonable(num_tokens_no_spec),
                "ngram_draft_token_ids": _jsonable(draft_ids),
            }
        )
        return draft_ids

    Scheduler.update_from_output = update_from_output
    Scheduler.update_draft_token_ids = update_draft_token_ids
    Scheduler.update_draft_token_ids_in_output = update_draft_token_ids_in_output
    NgramProposer.propose = ngram_propose
    _write({"event": "inferno_spec_trace_patch_installed"})


try:
    _install()
except Exception as exc:
    _write({"event": "inferno_spec_trace_patch_error", "error": repr(exc)})
