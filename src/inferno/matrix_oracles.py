from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jsonschema

from .matrix_config import MatrixCellConfig
from .prompt_families import PromptFamilyResult, generate_prompts
from .runner import (
    send_completion,
    send_openai_request,
    send_streaming_completion,
    send_streaming_openai_request,
    staggered_completion,
    utc_now,
)
from .models import OracleResult, RequestRecord, ResponseRecord


DEFAULT_STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{4}$"},
        "status": {"type": "string", "enum": ["queued", "running", "done"]},
        "scores": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 9},
            "minItems": 3,
            "maxItems": 3,
        },
    },
    "required": ["id", "status", "scores"],
    "additionalProperties": False,
}


@dataclass
class MatrixOracleExecution:
    status: str
    explanation: str
    oracle_result: OracleResult | None
    requests: list[RequestRecord] = field(default_factory=list)
    responses: list[ResponseRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    prompt_note: str | None = None


def _generation_value(generation: dict[str, Any], key: str, default: Any) -> Any:
    value = generation.get(key, default)
    return value if value is not None else default


def _payload(model: str, prompt: str, generation: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(_generation_value(generation, "max_tokens", 32)),
        "temperature": float(_generation_value(generation, "temperature", 0)),
        "top_p": float(_generation_value(generation, "top_p", 1)),
        "seed": int(_generation_value(generation, "seed", 42)),
    }
    if "stop" in generation:
        payload["stop"] = generation["stop"]
    if extra:
        payload.update(extra)
    return payload


def _request(
    request_id: str,
    *,
    scenario: str,
    role: str,
    model: str,
    prompt: str,
    generation: dict[str, Any],
    extra_payload: dict[str, Any] | None = None,
) -> RequestRecord:
    return RequestRecord(
        request_id=request_id,
        scenario=scenario,
        role=role,
        prompt=prompt,
        payload=_payload(model, prompt, generation, extra_payload),
        start_time=utc_now(),
    )


def _status_from_booleans(results: list[bool], *, fail_label: str, pass_label: str, flaky_label: str) -> tuple[str, str]:
    if not results:
        return "inconclusive", "No comparable outputs were produced."
    passes = sum(1 for item in results if item)
    fails = len(results) - passes
    if fails == 0:
        return "pass", f"{pass_label} ({passes}/{len(results)} comparisons)."
    if passes == 0:
        return "fail", f"{fail_label} ({fails}/{len(results)} comparisons)."
    return "flaky", f"{flaky_label} ({fails} mismatches, {passes} matches)."


def _health_url_for(cell: MatrixCellConfig, key: str) -> str | None:
    url = cell.urls.get(key)
    if url:
        return url.rstrip("/")
    return None


async def _healthcheck(url: str, timeout_s: float) -> None:
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
        response = await client.get(f"{url}/models")
        response.raise_for_status()


def _make_setup_failed(cell: MatrixCellConfig, explanation: str) -> MatrixOracleExecution:
    return MatrixOracleExecution(
        status="setup-failed",
        explanation=explanation,
        oracle_result=None,
        metadata={"cell_id": cell.id},
    )


async def _prepare_prompts(cell: MatrixCellConfig, generation: dict[str, Any]) -> PromptFamilyResult:
    params = cell.parameters.get("prompt_params") if isinstance(cell.parameters.get("prompt_params"), dict) else {}
    params = dict(params)
    params.setdefault("model", cell.model)
    prompt_literal = cell.parameters.get("prompt_literal")
    if isinstance(prompt_literal, str) and prompt_literal:
        return PromptFamilyResult(prompts=[prompt_literal])
    count = int(cell.parameters.get("prompt_count", 1))
    seed = int(_generation_value(generation, "seed", 42))
    return generate_prompts(cell.prompt_family, count=count, seed=seed, parameters=params)


def _request_for_endpoint(request: RequestRecord, endpoint: str) -> RequestRecord:
    if endpoint not in {"chat", "chat_completions"}:
        return request
    payload = dict(request.payload)
    prompt = str(payload.pop("prompt", request.prompt))
    payload["messages"] = [{"role": "user", "content": prompt}]
    request.payload = payload
    return request


async def run_prefix_cache(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    pc_url = _health_url_for(cell, "pc") or _health_url_for(cell, "base")
    nopc_url = _health_url_for(cell, "nopc")
    if not pc_url or not nopc_url:
        return _make_setup_failed(cell, "prefix_cache oracle requires both `pc` and `nopc` URLs.")

    generation = dict(cell.generation)
    prompt_result = await _prepare_prompts(cell, generation)
    repetitions = max(1, int(cell.repetitions))
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    cold_match: bool | None = None
    warm_matches: list[bool] = []
    errors: list[str] = []
    timeout = httpx.Timeout(timeout_s)
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            await _healthcheck(pc_url, timeout_s)
            await _healthcheck(nopc_url, timeout_s)
        except httpx.HTTPError as exc:
            return _make_setup_failed(cell, f"health check failed: {exc}")

        prompt = prompt_result.prompts[0]

        initial_outputs: dict[str, str | None] = {}
        for request_id, url, role in [
            (f"{cell.id}-nopc-baseline", nopc_url, "nopc_baseline"),
            (f"{cell.id}-pc-cold", pc_url, "pc_cold"),
        ]:
            req = _request(
                request_id,
                scenario="matrix_prefix_cache",
                role=role,
                model=cell.model,
                prompt=prompt,
                generation=generation,
            )
            recorded, response = await send_completion(client, url, req)
            requests.append(recorded)
            responses.append(response)
            initial_outputs[role] = response.output_text
            if response.error or response.http_status != 200 or response.timed_out:
                errors.append(f"{request_id}: {response.error or response.http_status}")

        initial_baseline = initial_outputs.get("nopc_baseline")
        cold = initial_outputs.get("pc_cold")
        if initial_baseline is not None and cold is not None:
            cold_match = cold == initial_baseline

        for rep in range(repetitions):
            local_outputs: dict[str, str | None] = {}
            for request_id, url, role in [
                (f"{cell.id}-rep{rep + 1:02d}-nopc", nopc_url, "nopc"),
                (f"{cell.id}-rep{rep + 1:02d}-pc-warm", pc_url, "pc_warm"),
            ]:
                req = _request(
                    request_id,
                    scenario="matrix_prefix_cache",
                    role=role,
                    model=cell.model,
                    prompt=prompt,
                    generation=generation,
                )
                recorded, response = await send_completion(client, url, req)
                requests.append(recorded)
                responses.append(response)
                local_outputs[role] = response.output_text
                if response.error or response.http_status != 200 or response.timed_out:
                    errors.append(f"{request_id}: {response.error or response.http_status}")
            baseline = local_outputs.get("nopc")
            warm = local_outputs.get("pc_warm")
            if baseline is not None and warm is not None:
                warm_matches.append(warm == baseline)

    if errors and len(errors) == len(requests):
        return _make_setup_failed(cell, f"all requests failed: {errors[0]}")

    if cold_match is None or not warm_matches:
        status = "inconclusive"
        explanation = "Prefix-cache oracle did not produce enough comparable outputs."
    elif not cold_match:
        status = "fail"
        explanation = "Prefix-cache cold request diverged from no-prefix-cache baseline."
    elif all(warm_matches):
        status = "pass"
        explanation = f"Prefix-cache cold and warm outputs matched no-prefix-cache baseline ({len(warm_matches)}/{len(warm_matches)} warm comparisons)."
    elif not any(warm_matches):
        status = "fail"
        explanation = f"Prefix-cache warm output diverged after cold output matched baseline ({len(warm_matches)}/{len(warm_matches)} warm comparisons)."
    else:
        status = "flaky"
        mismatches = sum(1 for matched in warm_matches if not matched)
        explanation = f"Prefix-cache warm differential was intermittent ({mismatches} mismatches, {len(warm_matches) - mismatches} matches)."
    if errors:
        status = "inconclusive" if status in {"pass", "flaky"} else status
        explanation += f" {len(errors)} request errors observed."

    oracle_status = "fail" if status in {"fail", "flaky"} else "pass" if status == "pass" else "inconclusive"
    oracle = OracleResult(
        oracle_name="prefix_cache",
        status=oracle_status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=explanation,
    )
    return MatrixOracleExecution(
        status=status,
        explanation=explanation,
        oracle_result=oracle,
        requests=requests,
        responses=responses,
        metadata={"cold_match": cold_match, "warm_matches": warm_matches},
        prompt_note=prompt_result.note,
    )


async def run_streaming_vs_nonstreaming(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    base_url = _health_url_for(cell, "stream") or _health_url_for(cell, "base")
    if not base_url:
        return _make_setup_failed(cell, "streaming_vs_nonstreaming oracle requires `stream` or `base` URL.")

    generation = dict(cell.generation)
    prompt_result = await _prepare_prompts(cell, generation)
    prompts = prompt_result.prompts[: max(1, int(cell.parameters.get("prompt_count", len(prompt_result.prompts))))]
    repetitions = max(1, int(cell.repetitions))
    timeout = httpx.Timeout(timeout_s)
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    matches: list[bool] = []
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            await _healthcheck(base_url, timeout_s)
        except httpx.HTTPError as exc:
            return _make_setup_failed(cell, f"health check failed: {exc}")
        for rep in range(repetitions):
            for idx, prompt in enumerate(prompts):
                normal_req = _request(
                    f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-normal",
                    scenario="matrix_streaming_vs_nonstreaming",
                    role="normal",
                    model=cell.model,
                    prompt=prompt,
                    generation=generation,
                )
                stream_req = _request(
                    f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-stream",
                    scenario="matrix_streaming_vs_nonstreaming",
                    role="stream",
                    model=cell.model,
                    prompt=prompt,
                    generation=generation,
                )
                normal_recorded, normal_resp = await send_completion(client, base_url, normal_req)
                stream_recorded, stream_resp = await send_streaming_completion(client, base_url, stream_req)
                requests.extend([normal_recorded, stream_recorded])
                responses.extend([normal_resp, stream_resp])
                if normal_resp.error or stream_resp.error or normal_resp.http_status != 200 or stream_resp.http_status != 200:
                    errors.append(normal_req.request_id)
                    continue
                matches.append(normal_resp.output_text == stream_resp.output_text)

    if errors and not matches:
        return _make_setup_failed(cell, "streaming requests failed before comparison.")

    status, explanation = _status_from_booleans(
        matches,
        fail_label="Streaming and non-streaming outputs diverged",
        pass_label="Streaming and non-streaming final text matched",
        flaky_label="Streaming/non-streaming comparisons were inconsistent",
    )
    if errors:
        status = "inconclusive" if status in {"pass", "flaky"} else status
        explanation += f" {len(errors)} request pair(s) had errors."

    oracle_status = "fail" if status in {"fail", "flaky"} else "pass" if status == "pass" else "inconclusive"
    oracle = OracleResult(
        oracle_name="streaming_vs_nonstreaming",
        status=oracle_status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=explanation,
    )
    return MatrixOracleExecution(
        status=status,
        explanation=explanation,
        oracle_result=oracle,
        requests=requests,
        responses=responses,
        metadata={"matches": matches},
        prompt_note=prompt_result.note,
    )


async def run_speculative_lossless(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    baseline_url = _health_url_for(cell, "baseline") or _health_url_for(cell, "base")
    if not baseline_url:
        return _make_setup_failed(cell, "speculative_lossless oracle requires `baseline` or `base` URL.")

    spec_urls: dict[str, str] = {}
    if "spec_urls" in cell.parameters and isinstance(cell.parameters["spec_urls"], dict):
        spec_urls.update({str(key): str(value).rstrip("/") for key, value in cell.parameters["spec_urls"].items()})
    if "spec" in cell.urls:
        spec_urls["spec"] = cell.urls["spec"].rstrip("/")
    for key, value in cell.urls.items():
        if key.startswith("spec_"):
            spec_urls[key] = value.rstrip("/")
    if not spec_urls:
        return _make_setup_failed(cell, "speculative_lossless oracle requires one or more speculative URLs.")

    generation = dict(cell.generation)
    prompt_result = await _prepare_prompts(cell, generation)
    prompts = prompt_result.prompts[: max(1, int(cell.parameters.get("prompt_count", len(prompt_result.prompts))))]
    repetitions = max(1, int(cell.repetitions))
    timeout = httpx.Timeout(timeout_s)
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    matches: list[bool] = []
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            await _healthcheck(baseline_url, timeout_s)
            for url in spec_urls.values():
                await _healthcheck(url, timeout_s)
        except httpx.HTTPError as exc:
            return _make_setup_failed(cell, f"health check failed: {exc}")

        for rep in range(repetitions):
            for idx, prompt in enumerate(prompts):
                baseline_req = _request(
                    f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-baseline",
                    scenario="matrix_speculative_lossless",
                    role="baseline",
                    model=cell.model,
                    prompt=prompt,
                    generation=generation,
                )
                baseline_recorded, baseline_resp = await send_completion(client, baseline_url, baseline_req)
                requests.append(baseline_recorded)
                responses.append(baseline_resp)
                if baseline_resp.error or baseline_resp.http_status != 200:
                    errors.append(baseline_req.request_id)
                    continue

                for spec_name, spec_url in spec_urls.items():
                    spec_req = _request(
                        f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-{spec_name}",
                        scenario="matrix_speculative_lossless",
                        role=spec_name,
                        model=cell.model,
                        prompt=prompt,
                        generation=generation,
                    )
                    spec_recorded, spec_resp = await send_completion(client, spec_url, spec_req)
                    requests.append(spec_recorded)
                    responses.append(spec_resp)
                    if spec_resp.error or spec_resp.http_status != 200:
                        errors.append(spec_req.request_id)
                        continue
                    matches.append(spec_resp.output_text == baseline_resp.output_text)

    if errors and not matches:
        return _make_setup_failed(cell, "speculative endpoints failed before comparisons.")

    status, explanation = _status_from_booleans(
        matches,
        fail_label="Speculative decoding diverged from baseline output",
        pass_label="Speculative decoding matched baseline output",
        flaky_label="Speculative decoding comparisons were inconsistent",
    )
    if errors:
        status = "inconclusive" if status in {"pass", "flaky"} else status
        explanation += f" {len(errors)} request(s) had errors."

    oracle_status = "fail" if status in {"fail", "flaky"} else "pass" if status == "pass" else "inconclusive"
    oracle = OracleResult(
        oracle_name="speculative_lossless",
        status=oracle_status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=explanation,
    )
    return MatrixOracleExecution(
        status=status,
        explanation=explanation,
        oracle_result=oracle,
        requests=requests,
        responses=responses,
        metadata={"matches": matches, "spec_urls": spec_urls},
        prompt_note=prompt_result.note,
    )


async def run_batch_invariance(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    base_url = _health_url_for(cell, "batch_invariant") or _health_url_for(cell, "base")
    if not base_url:
        return _make_setup_failed(cell, "batch_invariance oracle requires `batch_invariant` or `base` URL.")

    generation = dict(cell.generation)
    prompt_result = await _prepare_prompts(cell, generation)
    target_prompt = prompt_result.prompts[0]
    repetitions = max(1, int(cell.repetitions))
    batch_sizes = cell.parameters.get("batch_sizes", [8])
    if not isinstance(batch_sizes, list) or not batch_sizes:
        batch_sizes = [8]
    orderings = cell.parameters.get("orderings", ["target_first", "target_last"])
    if not isinstance(orderings, list) or not orderings:
        orderings = ["target_first", "target_last"]
    stagger_s = float(cell.parameters.get("stagger_s", 0.01))
    timeout = httpx.Timeout(timeout_s)

    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    matches: list[bool] = []
    errors: list[str] = []
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            await _healthcheck(base_url, timeout_s)
        except httpx.HTTPError as exc:
            return _make_setup_failed(cell, f"health check failed: {exc}")

        for rep in range(repetitions):
            solo_req = _request(
                f"{cell.id}-rep{rep + 1:02d}-solo",
                scenario="matrix_batch_invariance",
                role="solo_target",
                model=cell.model,
                prompt=target_prompt,
                generation=generation,
            )
            solo_recorded, solo_resp = await send_completion(client, base_url, solo_req)
            requests.append(solo_recorded)
            responses.append(solo_resp)
            if solo_resp.error or solo_resp.http_status != 200:
                errors.append(solo_req.request_id)
                continue

            for size in [max(2, int(value)) for value in batch_sizes]:
                distractor_count = size - 1
                distractors = generate_prompts(
                    "random_alnum",
                    count=distractor_count,
                    seed=int(_generation_value(generation, "seed", 42)) + rep + size,
                    parameters={"length": int(cell.parameters.get("distractor_length", 256))},
                ).prompts
                for ordering in orderings:
                    target_req = _request(
                        f"{cell.id}-rep{rep + 1:02d}-batch{size}-{ordering}-target",
                        scenario="matrix_batch_invariance",
                        role="batch_target",
                        model=cell.model,
                        prompt=target_prompt,
                        generation=generation,
                    )
                    reqs = [
                        _request(
                            f"{cell.id}-rep{rep + 1:02d}-batch{size}-{ordering}-distractor-{idx + 1}",
                            scenario="matrix_batch_invariance",
                            role="distractor",
                            model=cell.model,
                            prompt=prompt,
                            generation={
                                **generation,
                                "seed": int(_generation_value(generation, "seed", 42)) + idx + 1,
                            },
                        )
                        for idx, prompt in enumerate(distractors)
                    ]
                    if ordering == "target_last":
                        reqs = [*reqs, target_req]
                    else:
                        reqs = [target_req, *reqs]

                    tasks = [
                        staggered_completion(client, base_url, request, delay_s=index * stagger_s)
                        for index, request in enumerate(reqs)
                    ]
                    for recorded, response in await asyncio.gather(*tasks):
                        requests.append(recorded)
                        responses.append(response)
                        if response.error or response.http_status != 200:
                            errors.append(recorded.request_id)
                    target_response = next((response for response in responses if response.request_id == target_req.request_id), None)
                    if target_response and target_response.output_text is not None and solo_resp.output_text is not None:
                        matches.append(target_response.output_text == solo_resp.output_text)

    if errors and not matches:
        return _make_setup_failed(cell, "batch invariance comparisons failed before outputs were captured.")

    status, explanation = _status_from_booleans(
        matches,
        fail_label="Batch-invariance target output diverged from solo baseline",
        pass_label="Batch-invariance target matched solo baseline",
        flaky_label="Batch-invariance comparisons were inconsistent",
    )
    if errors:
        status = "inconclusive" if status in {"pass", "flaky"} else status
        explanation += f" {len(errors)} request(s) had errors."

    oracle_status = "fail" if status in {"fail", "flaky"} else "pass" if status == "pass" else "inconclusive"
    oracle = OracleResult(
        oracle_name="batch_invariance",
        status=oracle_status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=explanation,
    )
    return MatrixOracleExecution(
        status=status,
        explanation=explanation,
        oracle_result=oracle,
        requests=requests,
        responses=responses,
        metadata={"matches": matches, "batch_sizes": batch_sizes, "orderings": orderings},
        prompt_note=prompt_result.note,
    )


def _parse_json_from_text(text: str | None) -> tuple[Any | None, str | None]:
    if text is None:
        return None, "missing output text"
    stripped = text.strip()
    if not stripped:
        return None, "empty output text"
    candidates = [stripped]
    if "```" in stripped:
        candidates.append(stripped.replace("```json", "").replace("```", "").strip())
    if "{" in stripped and "}" in stripped:
        start = stripped.find("{")
        end = stripped.rfind("}")
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError:
            continue
    return None, "could not parse output as JSON"


async def run_structured_output(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    base_url = _health_url_for(cell, "structured") or _health_url_for(cell, "base")
    if not base_url:
        return _make_setup_failed(cell, "structured_output oracle requires `structured` or `base` URL.")

    schema = cell.parameters.get("schema")
    if not isinstance(schema, dict):
        schema_path = cell.parameters.get("schema_path")
        if isinstance(schema_path, str) and Path(schema_path).exists():
            schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        else:
            schema = DEFAULT_STRUCTURED_SCHEMA

    generation = dict(cell.generation)
    prompt_result = await _prepare_prompts(cell, generation)
    prompts = prompt_result.prompts[: max(1, int(cell.parameters.get("prompt_count", len(prompt_result.prompts))))]
    repetitions = max(1, int(cell.repetitions))
    modes = cell.parameters.get("modes", ["solo_nonstream"])
    if not isinstance(modes, list) or not modes:
        modes = ["solo_nonstream"]
    endpoint = str(cell.parameters.get("endpoint", "completions"))
    if endpoint not in {"completions", "chat", "chat_completions"}:
        return _make_setup_failed(cell, f"structured_output endpoint `{endpoint}` is unsupported.")
    format_mode = str(cell.parameters.get("format_mode", "response_format_json_schema"))
    payload_extra = cell.parameters.get("payload_extra")
    if not isinstance(payload_extra, dict):
        payload_extra = {}
    timeout = httpx.Timeout(timeout_s)
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    validities: list[bool] = []
    stream_matches: list[bool] = []
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            await _healthcheck(base_url, timeout_s)
        except httpx.HTTPError as exc:
            return _make_setup_failed(cell, f"health check failed: {exc}")

        for rep in range(repetitions):
            for idx, prompt in enumerate(prompts):
                response_format = {
                    "type": "json_schema",
                    "json_schema": {"name": "inferno_structured", "schema": schema},
                }
                structured_extra = dict(payload_extra)
                if format_mode == "response_format_json_schema":
                    structured_extra["response_format"] = response_format
                elif format_mode == "guided_json":
                    structured_extra["guided_json"] = schema
                elif format_mode == "none":
                    pass
                else:
                    return _make_setup_failed(cell, f"structured_output format_mode `{format_mode}` is unsupported.")
                if "solo_nonstream" in modes or "stream_nonstream" in modes:
                    normal_req = _request_for_endpoint(_request(
                        f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-normal",
                        scenario="matrix_structured_output",
                        role="normal",
                        model=cell.model,
                        prompt=prompt,
                        generation=generation,
                        extra_payload=structured_extra,
                    ), endpoint)
                    normal_recorded, normal_resp = await send_openai_request(client, base_url, normal_req, endpoint=endpoint)
                    requests.append(normal_recorded)
                    responses.append(normal_resp)
                    if normal_resp.error or normal_resp.http_status != 200:
                        errors.append(normal_req.request_id)
                    else:
                        parsed, parse_error = _parse_json_from_text(normal_resp.output_text)
                        if parse_error:
                            validities.append(False)
                        else:
                            try:
                                jsonschema.validate(instance=parsed, schema=schema)
                                validities.append(True)
                            except jsonschema.ValidationError:
                                validities.append(False)

                if "stream_nonstream" in modes:
                    stream_req = _request_for_endpoint(_request(
                        f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-stream",
                        scenario="matrix_structured_output",
                        role="stream",
                        model=cell.model,
                        prompt=prompt,
                        generation=generation,
                        extra_payload=structured_extra,
                    ), endpoint)
                    stream_recorded, stream_resp = await send_streaming_openai_request(
                        client, base_url, stream_req, endpoint=endpoint
                    )
                    requests.append(stream_recorded)
                    responses.append(stream_resp)
                    if stream_resp.error or stream_resp.http_status != 200:
                        errors.append(stream_req.request_id)
                    else:
                        parsed, parse_error = _parse_json_from_text(stream_resp.output_text)
                        if parse_error:
                            validities.append(False)
                        else:
                            try:
                                jsonschema.validate(instance=parsed, schema=schema)
                                validities.append(True)
                            except jsonschema.ValidationError:
                                validities.append(False)
                        normal_response = next(
                            (
                                response
                                for response in responses
                                if response.request_id == f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-normal"
                            ),
                            None,
                        )
                        if normal_response and normal_response.output_text is not None and stream_resp.output_text is not None:
                            stream_matches.append(normal_response.output_text == stream_resp.output_text)

                if "concurrent" in modes:
                    concurrent_count = max(2, int(cell.parameters.get("concurrent_count", 4)))
                    concurrent_requests = [
                        _request_for_endpoint(_request(
                            f"{cell.id}-rep{rep + 1:02d}-prompt{idx + 1:02d}-concurrent-{item + 1}",
                            scenario="matrix_structured_output",
                            role="concurrent",
                            model=cell.model,
                            prompt=prompt,
                            generation=generation,
                            extra_payload=structured_extra,
                        ), endpoint)
                        for item in range(concurrent_count)
                    ]
                    tasks = [
                        send_openai_request(client, base_url, request, endpoint=endpoint)
                        for request in concurrent_requests
                    ]
                    for recorded, response in await asyncio.gather(*tasks):
                        requests.append(recorded)
                        responses.append(response)
                        if response.error or response.http_status != 200:
                            errors.append(recorded.request_id)
                            continue
                        parsed, parse_error = _parse_json_from_text(response.output_text)
                        if parse_error:
                            validities.append(False)
                            continue
                        try:
                            jsonschema.validate(instance=parsed, schema=schema)
                            validities.append(True)
                        except jsonschema.ValidationError:
                            validities.append(False)

    if errors and not validities:
        return _make_setup_failed(cell, "structured-output requests failed before any JSON validation.")

    status, explanation = _status_from_booleans(
        validities,
        fail_label="Structured-output validation failed",
        pass_label="Structured outputs parsed and validated",
        flaky_label="Structured-output validation was intermittent",
    )
    if stream_matches:
        stream_status, stream_note = _status_from_booleans(
            stream_matches,
            fail_label="stream/non-stream final text diverged",
            pass_label="stream/non-stream final text matched",
            flaky_label="stream/non-stream comparisons were intermittent",
        )
        explanation += f" Stream check: {stream_note}"
        if stream_status == "fail" and status == "pass":
            status = "fail"
        elif stream_status == "flaky" and status == "pass":
            status = "flaky"
    if errors:
        status = "inconclusive" if status in {"pass", "flaky"} else status
        explanation += f" {len(errors)} request(s) had errors."

    oracle_status = "fail" if status in {"fail", "flaky"} else "pass" if status == "pass" else "inconclusive"
    oracle = OracleResult(
        oracle_name="structured_output",
        status=oracle_status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=explanation,
    )
    return MatrixOracleExecution(
        status=status,
        explanation=explanation,
        oracle_result=oracle,
        requests=requests,
        responses=responses,
        metadata={
            "validities": validities,
            "stream_matches": stream_matches,
            "endpoint": endpoint,
            "format_mode": format_mode,
        },
        prompt_note=prompt_result.note,
    )


async def run_cell_oracle(cell: MatrixCellConfig, timeout_s: float) -> MatrixOracleExecution:
    if cell.oracle == "prefix_cache":
        return await run_prefix_cache(cell, timeout_s)
    if cell.oracle == "batch_invariance":
        return await run_batch_invariance(cell, timeout_s)
    if cell.oracle == "streaming_vs_nonstreaming":
        return await run_streaming_vs_nonstreaming(cell, timeout_s)
    if cell.oracle == "speculative_lossless":
        return await run_speculative_lossless(cell, timeout_s)
    if cell.oracle == "structured_output":
        return await run_structured_output(cell, timeout_s)
    return _make_setup_failed(cell, f"unsupported oracle `{cell.oracle}`")
