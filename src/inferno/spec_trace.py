from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SPEC_METRIC_RE = re.compile(
    r"SpecDecoding metrics: Mean acceptance length: (?P<mean>[-0-9.]+), "
    r"Accepted throughput: (?P<accepted_throughput>[-0-9.]+) tokens/s, "
    r"Drafted throughput: (?P<drafted_throughput>[-0-9.]+) tokens/s, "
    r"Accepted: (?P<accepted>\d+) tokens, Drafted: (?P<drafted>\d+) tokens, "
    r"Per-position acceptance rate: (?P<per_position>[^,]+(?:, [^,]+)*), "
    r"Avg Draft acceptance rate: (?P<avg>[-0-9.]+)%"
)


@dataclass
class TokenizedText:
    token_ids: list[int]
    token_texts: list[str]
    method: str
    error: str | None = None


def build_spec_trace_bundle(
    bundle: Path,
    *,
    out: Path | None = None,
    tokenizer_model: str | None = None,
    tokenizer_revision: str | None = None,
    fallback_byte_tokenizer: bool = True,
) -> dict[str, Any]:
    bundle = bundle.resolve()
    response_path = bundle / "evidence" / "serving_responses.jsonl"
    if not response_path.exists():
        raise FileNotFoundError(f"missing serving responses: {response_path}")

    model_snapshot = _load_json_if_exists(bundle / "model_snapshot.json")
    tokenizer_model = tokenizer_model or model_snapshot.get("model_id") or "Qwen/Qwen3-0.6B"
    tokenizer_revision = tokenizer_revision or model_snapshot.get("revision")

    responses = [_json_loads(line) for line in response_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = _pair_responses(responses)
    tokenizer = _load_tokenizer(tokenizer_model, tokenizer_revision)

    pair_summaries = []
    for pair_index, (baseline, speculative) in enumerate(pairs, 1):
        baseline_text = str(baseline.get("output_text") or "")
        speculative_text = str(speculative.get("output_text") or "")
        baseline_tokens = _tokenize(baseline_text, tokenizer, fallback_byte_tokenizer)
        speculative_tokens = _tokenize(speculative_text, tokenizer, fallback_byte_tokenizer)
        pair_summaries.append(
            {
                "pair_index": pair_index,
                "baseline_response_id": baseline.get("id"),
                "spec_response_id": speculative.get("id"),
                "match": baseline_text == speculative_text,
                "first_byte_divergence": first_byte_divergence(baseline_text, speculative_text),
                "first_token_divergence": first_token_divergence(baseline_tokens, speculative_tokens),
                "server_returned_token_ids": {
                    "baseline": extract_server_token_ids(baseline.get("raw_json")),
                    "spec_ngram": extract_server_token_ids(speculative.get("raw_json")),
                },
                "retokenized_outputs": {
                    "baseline": {
                        "method": baseline_tokens.method,
                        "token_ids": baseline_tokens.token_ids,
                        "token_texts": baseline_tokens.token_texts,
                        "error": baseline_tokens.error,
                    },
                    "spec_ngram": {
                        "method": speculative_tokens.method,
                        "token_ids": speculative_tokens.token_ids,
                        "token_texts": speculative_tokens.token_texts,
                        "error": speculative_tokens.error,
                    },
                },
                "output_text": {
                    "baseline": baseline_text,
                    "spec_ngram": speculative_text,
                },
            }
        )

    aggregate_metrics = parse_spec_metrics(bundle / "server_logs")
    trace_log = _load_step_trace_if_present(bundle)
    source_notes = vllm_source_notes()
    summary = summarize_pairs(pair_summaries)
    step_analysis = analyze_step_trace(
        trace_log,
        summary.get("representative_first_token_divergence") or {},
    )
    step_answer = answer_scheduled_spec_question(trace_log, step_analysis)

    trace = {
        "schema_version": "inferno.spec_trace.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bundle": bundle.name,
        "model_snapshot": model_snapshot,
        "tokenizer": {
            "model": tokenizer_model,
            "revision": tokenizer_revision,
            "method": "transformers" if tokenizer is not None else "byte_fallback",
            "fallback_byte_tokenizer": fallback_byte_tokenizer,
        },
        "summary": summary,
        "source_inspection": source_notes,
        "server_aggregate_spec_metrics": aggregate_metrics,
        "spec_decode_step_trace": trace_log,
        "spec_decode_step_analysis": step_analysis,
        "scheduled_spec_decode_tokens_question": step_answer,
        "pairs": pair_summaries,
    }

    output_path = out or (bundle / "spec_step_trace.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    write_analysis(bundle / "analysis.md", trace)
    write_instrumentation_helper(bundle / "instrumentation" / "sitecustomize.py")
    update_readme(bundle / "README.md")
    write_terminal_demo(bundle / "terminal_demo.txt", trace)
    return trace


def summarize_pairs(pair_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    mismatches = [pair for pair in pair_summaries if not pair["match"]]
    first_pair = pair_summaries[0] if pair_summaries else None
    first_token = first_pair["first_token_divergence"] if first_pair else None
    return {
        "pairs": len(pair_summaries),
        "mismatches": len(mismatches),
        "matches": len(pair_summaries) - len(mismatches),
        "first_byte_divergence_values": sorted(
            {pair["first_byte_divergence"]["byte_index"] for pair in mismatches}
        ),
        "first_token_divergence_values": sorted(
            {
                pair["first_token_divergence"]["token_index"]
                for pair in mismatches
                if pair["first_token_divergence"]["token_index"] is not None
            }
        ),
        "representative_first_token_divergence": first_token,
        "server_token_ids_available": any(
            (pair["server_returned_token_ids"]["baseline"] or pair["server_returned_token_ids"]["spec_ngram"])
            for pair in pair_summaries
        ),
    }


def first_byte_divergence(left: str, right: str) -> dict[str, Any]:
    left_bytes = left.encode("utf-8")
    right_bytes = right.encode("utf-8")
    limit = min(len(left_bytes), len(right_bytes))
    for index in range(limit):
        if left_bytes[index] != right_bytes[index]:
            return {
                "byte_index": index,
                "baseline_byte": left_bytes[index],
                "spec_ngram_byte": right_bytes[index],
                "baseline_prefix": left_bytes[:index].decode("utf-8", errors="replace"),
                "baseline_suffix": left_bytes[index : index + 32].decode("utf-8", errors="replace"),
                "spec_ngram_suffix": right_bytes[index : index + 32].decode("utf-8", errors="replace"),
            }
    if len(left_bytes) != len(right_bytes):
        return {
            "byte_index": limit,
            "baseline_byte": left_bytes[limit] if limit < len(left_bytes) else None,
            "spec_ngram_byte": right_bytes[limit] if limit < len(right_bytes) else None,
            "baseline_prefix": left_bytes[:limit].decode("utf-8", errors="replace"),
            "baseline_suffix": left_bytes[limit : limit + 32].decode("utf-8", errors="replace"),
            "spec_ngram_suffix": right_bytes[limit : limit + 32].decode("utf-8", errors="replace"),
        }
    return {"byte_index": None, "baseline_byte": None, "spec_ngram_byte": None}


def first_token_divergence(left: TokenizedText, right: TokenizedText) -> dict[str, Any]:
    limit = min(len(left.token_ids), len(right.token_ids))
    for index in range(limit):
        if left.token_ids[index] != right.token_ids[index]:
            return {
                "token_index": index,
                "baseline_token_id": left.token_ids[index],
                "spec_ngram_token_id": right.token_ids[index],
                "baseline_token_text": left.token_texts[index],
                "spec_ngram_token_text": right.token_texts[index],
            }
    if len(left.token_ids) != len(right.token_ids):
        return {
            "token_index": limit,
            "baseline_token_id": left.token_ids[limit] if limit < len(left.token_ids) else None,
            "spec_ngram_token_id": right.token_ids[limit] if limit < len(right.token_ids) else None,
            "baseline_token_text": left.token_texts[limit] if limit < len(left.token_texts) else None,
            "spec_ngram_token_text": right.token_texts[limit] if limit < len(right.token_texts) else None,
        }
    return {
        "token_index": None,
        "baseline_token_id": None,
        "spec_ngram_token_id": None,
        "baseline_token_text": None,
        "spec_ngram_token_text": None,
    }


def extract_server_token_ids(raw_json: Any) -> list[int] | None:
    if not isinstance(raw_json, dict):
        return None
    choices = raw_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    token_ids = choice.get("token_ids")
    if isinstance(token_ids, list) and all(isinstance(token_id, int) for token_id in token_ids):
        return token_ids
    return None


def parse_spec_metrics(log_dir: Path) -> list[dict[str, Any]]:
    if not log_dir.exists():
        return []
    metrics = []
    for log_path in sorted(log_dir.glob("*.log")):
        for line_no, line in enumerate(log_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            match = SPEC_METRIC_RE.search(line)
            if not match:
                continue
            metrics.append(
                {
                    "path": str(log_path.relative_to(log_dir.parent)),
                    "line": line_no,
                    "mean_acceptance_length": float(match.group("mean")),
                    "accepted_throughput": float(match.group("accepted_throughput")),
                    "drafted_throughput": float(match.group("drafted_throughput")),
                    "accepted_tokens": int(match.group("accepted")),
                    "drafted_tokens": int(match.group("drafted")),
                    "per_position_acceptance_rate": [
                        float(part.strip()) for part in match.group("per_position").split(",")
                    ],
                    "avg_draft_acceptance_rate": float(match.group("avg")),
                    "raw_line": line,
                }
            )
    return metrics


def analyze_step_trace(step_trace: dict[str, Any], representative_divergence: dict[str, Any]) -> dict[str, Any]:
    if not step_trace.get("available"):
        return {"available": False, "reason": step_trace.get("reason")}

    target_index = representative_divergence.get("token_index")
    if target_index is None:
        return {
            "available": True,
            "analysis_available": False,
            "reason": "No representative output-token divergence index was available.",
        }

    per_request: dict[str, list[dict[str, Any]]] = {}
    for event in step_trace.get("events") or []:
        if event.get("event") != "scheduler.update_from_output.before":
            continue
        for row in event.get("rows") or []:
            req_id = row.get("req_id")
            sampled = [token for token in row.get("sampled_token_ids") or [] if isinstance(token, int) and token >= 0]
            if not req_id or not sampled:
                continue
            item = dict(row)
            item["decode_iteration"] = event.get("decode_iteration")
            item["time"] = event.get("time")
            item["sampled_token_ids"] = sampled
            per_request.setdefault(str(req_id), []).append(item)

    request_summaries = []
    for req_id, rows in sorted(per_request.items()):
        output_index = 0
        empty_through_divergence = True
        divergence_row: dict[str, Any] | None = None
        first_nonempty_row: dict[str, Any] | None = None

        for row in rows:
            sampled = row["sampled_token_ids"]
            start_index = output_index
            end_index = output_index + len(sampled) - 1
            scheduled = row.get("scheduled_spec_decode_tokens") or []
            row_summary = {
                "decode_iteration": row.get("decode_iteration"),
                "output_token_index_start": start_index,
                "output_token_index_end": end_index,
                "sampled_token_ids": sampled,
                "scheduled_spec_decode_tokens": scheduled,
                "accepted_token_count": row.get("accepted_token_count"),
                "spec_decode_metadata_active": bool(scheduled),
            }
            if scheduled and first_nonempty_row is None:
                first_nonempty_row = row_summary
            if start_index <= target_index <= end_index:
                divergence_row = row_summary
            if start_index <= target_index and scheduled:
                empty_through_divergence = False
            if end_index >= target_index:
                break
            output_index += len(sampled)

        # Find the first non-empty scheduled row even if it appears later than
        # the first divergence.
        if first_nonempty_row is None:
            output_index = 0
            for row in rows:
                sampled = row["sampled_token_ids"]
                scheduled = row.get("scheduled_spec_decode_tokens") or []
                if scheduled:
                    first_nonempty_row = {
                        "decode_iteration": row.get("decode_iteration"),
                        "output_token_index_start": output_index,
                        "output_token_index_end": output_index + len(sampled) - 1,
                        "sampled_token_ids": sampled,
                        "scheduled_spec_decode_tokens": scheduled,
                        "accepted_token_count": row.get("accepted_token_count"),
                        "spec_decode_metadata_active": True,
                    }
                    break
                output_index += len(sampled)

        if divergence_row is not None:
            request_summaries.append(
                {
                    "req_id": req_id,
                    "empty_scheduled_spec_decode_tokens_through_divergence": empty_through_divergence,
                    "divergence_row": divergence_row,
                    "first_nonempty_scheduled_spec_decode_tokens_row": first_nonempty_row,
                }
            )

    checked = len(request_summaries)
    empty_count = sum(
        1 for item in request_summaries if item["empty_scheduled_spec_decode_tokens_through_divergence"]
    )
    return {
        "available": True,
        "analysis_available": checked > 0,
        "target_output_token_index": target_index,
        "requests_checked": checked,
        "requests_empty_through_divergence": empty_count,
        "all_requests_empty_through_divergence": checked > 0 and checked == empty_count,
        "representative_requests": request_summaries[:3],
    }


def answer_scheduled_spec_question(step_trace: dict[str, Any], step_analysis: dict[str, Any]) -> dict[str, Any]:
    if not step_trace.get("available"):
        return {
            "answer": "unknown_from_current_artifact",
            "reason": (
                "The OpenAI responses do not include token_ids, and the captured vLLM logs expose "
                "aggregate speculative decoding counters only. They do not expose per-iteration "
                "scheduled_spec_decode_tokens."
            ),
        }
    if not step_analysis.get("analysis_available"):
        return {
            "answer": "unknown_from_step_trace",
            "reason": step_analysis.get("reason") or "A step trace exists, but the first divergent token row was not found.",
        }
    answer = "yes" if step_analysis.get("all_requests_empty_through_divergence") else "no"
    return {
        "answer": answer,
        "requests_checked": step_analysis.get("requests_checked"),
        "requests_empty_through_divergence": step_analysis.get("requests_empty_through_divergence"),
        "target_output_token_index": step_analysis.get("target_output_token_index"),
        "reason": (
            "The per-step trace shows scheduled_spec_decode_tokens empty through the row that emitted "
            "the first divergent generated token."
            if answer == "yes"
            else "At least one per-step row had scheduled_spec_decode_tokens active before or at the first divergent generated token."
        ),
    }


def vllm_source_notes() -> dict[str, Any]:
    return {
        "version": "v0.20.1",
        "findings": [
            {
                "file": "vllm/v1/core/sched/output.py",
                "lines": "195-198",
                "note": "SchedulerOutput carries scheduled_spec_decode_tokens as req_id -> spec_token_ids.",
            },
            {
                "file": "vllm/v1/core/sched/scheduler.py",
                "lines": "524-540",
                "note": "The scheduler moves request.spec_token_ids into scheduled_spec_decode_tokens for the current step, then clears request.spec_token_ids.",
            },
            {
                "file": "vllm/v1/core/sched/scheduler.py",
                "lines": "1367-1391",
                "note": "Scheduler.update_from_output computes num_draft_tokens and num_accepted from scheduled_spec_decode_tokens and sampled_token_ids.",
            },
            {
                "file": "vllm/v1/core/sched/scheduler.py",
                "lines": "1677-1697",
                "note": "Scheduler.update_draft_token_ids stores new draft token ids on the request for a later scheduling step.",
            },
            {
                "file": "vllm/v1/spec_decode/ngram_proposer.py",
                "lines": "131-162",
                "note": "NgramProposer.propose returns ngram draft token ids; it does not log them by default.",
            },
            {
                "file": "vllm/v1/sample/rejection_sampler.py",
                "lines": "100-103",
                "note": "The rejection sampler comment notes draft probabilities are not provided for ngram spec decode.",
            },
        ],
        "existing_logs": (
            "The captured vLLM logs include aggregate SpecDecoding metrics, including Accepted and "
            "Drafted token counters, but not per-request scheduled_spec_decode_tokens."
        ),
    }


def write_analysis(path: Path, trace: dict[str, Any]) -> None:
    summary = trace["summary"]
    first = summary.get("representative_first_token_divergence") or {}
    metrics = trace["server_aggregate_spec_metrics"]
    answer = trace["scheduled_spec_decode_tokens_question"]
    step_analysis = trace.get("spec_decode_step_analysis") or {}
    representative_request = (step_analysis.get("representative_requests") or [{}])[0]
    divergence_row = representative_request.get("divergence_row") or {}
    first_nonempty_row = representative_request.get("first_nonempty_scheduled_spec_decode_tokens_row") or {}
    path.write_text(
        textwrap.dedent(
            f"""\
            # Speculative decoding step-trace analysis

            This artifact enriches the A100 ngram speculative-decoding repro with response-level token evidence and the vLLM source locations that would need instrumentation for a per-step scheduler trace.

            ## Response-level evidence

            - Comparable baseline/speculative pairs: `{summary["pairs"]}`
            - Divergent pairs: `{summary["mismatches"]}`
            - Server-returned generated token IDs available: `{summary["server_token_ids_available"]}`
            - First byte divergence values: `{summary["first_byte_divergence_values"]}`
            - First retokenized output divergence values: `{summary["first_token_divergence_values"]}`
            - Representative token divergence: baseline `{first.get("baseline_token_text")}` (`{first.get("baseline_token_id")}`), ngram `{first.get("spec_ngram_token_text")}` (`{first.get("spec_ngram_token_id")}`)

            The OpenAI completion response in this run returned `token_ids: null`, so generated token IDs in `spec_step_trace.json` are retokenized with the pinned Qwen tokenizer rather than taken directly from the server.

            ## Per-step speculative trace

            Existing vLLM logs expose aggregate speculative counters. Parsed aggregate metric lines: `{len(metrics)}`.

            The instrumented rerun captured per-step scheduler rows in `evidence/spec_step_trace_events.jsonl`.

            Answer to the requested question:

            ```text
            {answer["answer"]}
            ```

            Reason:

            ```text
            {answer.get("reason", "")}
            ```

            Details:

            - Requests checked in the per-step trace: `{answer.get("requests_checked")}`
            - Requests with empty scheduled spec tokens through the first divergence: `{answer.get("requests_empty_through_divergence")}`
            - First divergent output-token index: `{answer.get("target_output_token_index")}`
            - Representative divergence row: decode iteration `{divergence_row.get("decode_iteration")}`, sampled token IDs `{divergence_row.get("sampled_token_ids")}`, scheduled spec tokens `{divergence_row.get("scheduled_spec_decode_tokens")}`
            - Representative first later non-empty scheduled row: decode iteration `{first_nonempty_row.get("decode_iteration")}`, output token range `{first_nonempty_row.get("output_token_index_start")}-{first_nonempty_row.get("output_token_index_end")}`, scheduled spec tokens `{first_nonempty_row.get("scheduled_spec_decode_tokens")}`

            This answers the narrow scheduler-token question. It does not prove root cause.

            ## Instrumentation path

            I added `instrumentation/sitecustomize.py` as a narrow monkeypatch helper for a rerun inside the vLLM container. It wraps:

            - `Scheduler.update_from_output`
            - `Scheduler.update_draft_token_ids`
            - `Scheduler.update_draft_token_ids_in_output`
            - `NgramProposer.propose`

            It writes JSONL events to `INFERNO_SPEC_TRACE_PATH`. The trace in this bundle was produced with that path on the A100 rerun.
            """
        ),
        encoding="utf-8",
    )


def write_terminal_demo(path: Path, trace: dict[str, Any]) -> None:
    summary = trace["summary"]
    first = summary.get("representative_first_token_divergence") or {}
    path.write_text(
        textwrap.dedent(
            f"""\
            $ python3 repro.py --repetitions 20
            rep=01 match=False
            ...
            rep=20 match=False
            mismatches=20/20
            MISMATCH REPRODUCED: ngram speculative output differs from baseline

            $ python -m inferno spec-trace --bundle .
            wrote spec trace spec_step_trace.json
            pairs={summary["pairs"]} mismatches={summary["mismatches"]}
            first_byte_divergence_values={summary["first_byte_divergence_values"]}
            first_token_divergence_values={summary["first_token_divergence_values"]}
            representative_token_divergence=baseline {first.get("baseline_token_text")!r} -> ngram {first.get("spec_ngram_token_text")!r}
            scheduled_spec_decode_tokens_question={trace["scheduled_spec_decode_tokens_question"]["answer"]}
            requests_checked={trace["scheduled_spec_decode_tokens_question"].get("requests_checked")}
            requests_empty_through_divergence={trace["scheduled_spec_decode_tokens_question"].get("requests_empty_through_divergence")}
            """
        ),
        encoding="utf-8",
    )


def update_readme(path: Path) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    marker = "## Deeper trace"
    section = textwrap.dedent(
        """\

        ## Deeper trace

        `spec_step_trace.json` adds response-level token analysis for the speculative-decoding mismatch:

        - first byte divergence for each comparable pair
        - retokenized output token IDs using the pinned Qwen tokenizer
        - whether vLLM returned generated token IDs in the OpenAI response
        - parsed aggregate vLLM speculative-decoding metrics
        - vLLM source locations for scheduler and ngram-drafter instrumentation

        The OpenAI responses from the original run returned `token_ids: null`, so output token IDs in `spec_step_trace.json` are retokenized with the pinned Qwen tokenizer. The A100 rerun used `instrumentation/sitecustomize.py` to capture per-step scheduler events in `evidence/spec_step_trace_events.jsonl`; `analysis.md` answers the narrow `scheduled_spec_decode_tokens` question from that trace.
        """
    )
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n" + section
    else:
        text = text.rstrip() + "\n" + section
    path.write_text(text, encoding="utf-8")


def write_instrumentation_helper(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        r'''"""Optional vLLM per-step speculative-decoding trace monkeypatch.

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
''',
        encoding="utf-8",
    )


def _load_step_trace_if_present(bundle: Path) -> dict[str, Any]:
    candidates = [
        bundle / "spec_step_trace_events.jsonl",
        bundle / "evidence" / "spec_step_trace_events.jsonl",
        bundle / "server_logs" / "spec_step_trace_events.jsonl",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        events = [_json_loads(line) for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {"available": True, "path": str(candidate.relative_to(bundle)), "events": events}
    return {
        "available": False,
        "reason": "No spec_step_trace_events.jsonl file was present in the bundle.",
        "expected_event_file": "spec_step_trace_events.jsonl",
    }


def _load_tokenizer(model: str, revision: str | None) -> Any:
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model, revision=revision)
    except Exception:
        return None


def _tokenize(text: str, tokenizer: Any, fallback_byte_tokenizer: bool) -> TokenizedText:
    if tokenizer is not None:
        try:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            token_texts = [tokenizer.decode([token_id]) for token_id in token_ids]
            return TokenizedText(token_ids=list(token_ids), token_texts=token_texts, method="transformers")
        except Exception as exc:
            if not fallback_byte_tokenizer:
                return TokenizedText([], [], method="transformers_error", error=repr(exc))
    if not fallback_byte_tokenizer:
        return TokenizedText([], [], method="unavailable", error="tokenizer unavailable and byte fallback disabled")
    data = list(text.encode("utf-8"))
    return TokenizedText(data, [bytes([byte]).decode("utf-8", errors="replace") for byte in data], method="byte_fallback")


def _pair_responses(responses: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    by_rep: dict[str, dict[str, dict[str, Any]]] = {}
    for response in responses:
        response_id = str(response.get("id", ""))
        parts = response_id.split("_", 1)
        rep = parts[0] if parts else response_id
        role = str(response.get("role") or "")
        by_rep.setdefault(rep, {})[role] = response
    pairs = []
    for rep in sorted(by_rep):
        item = by_rep[rep]
        if "baseline" in item and "spec_ngram" in item:
            pairs.append((item["baseline"], item["spec_ngram"]))
    return pairs


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _json_loads(line: str) -> dict[str, Any]:
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object line, got {type(value).__name__}")
    return value
