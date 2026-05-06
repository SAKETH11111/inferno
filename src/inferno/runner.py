from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .environment import collect_environment, docker_digest, git_sha
from .models import (
    ManifestInfo,
    OracleResult,
    RequestRecord,
    ResponseRecord,
    ScenarioInfo,
    TargetInfo,
    Trace,
)
from .prompts import DISTRACTOR_PROMPTS, TARGET_PROMPT


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def completion_payload(model: str, prompt: str, *, max_tokens: int, seed: int) -> dict[str, Any]:
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
    }


def extract_output_text(raw_json: dict[str, Any] | None) -> str | None:
    if not raw_json:
        return None
    choices = raw_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    if isinstance(first.get("text"), str):
        return first["text"]
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    delta = first.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("content"), str):
        return delta["content"]
    return None


async def check_health(base_url: str, timeout_s: float) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        response = await client.get(f"{base_url.rstrip('/')}/models")
        response.raise_for_status()
        return response.json()


async def send_completion(
    client: httpx.AsyncClient,
    base_url: str,
    request: RequestRecord,
) -> tuple[RequestRecord, ResponseRecord]:
    return await send_openai_request(client, base_url, request, endpoint="completions")


async def send_openai_request(
    client: httpx.AsyncClient,
    base_url: str,
    request: RequestRecord,
    *,
    endpoint: str = "completions",
) -> tuple[RequestRecord, ResponseRecord]:
    start = time.perf_counter()
    request.start_time = utc_now()
    endpoint_path = "chat/completions" if endpoint in {"chat", "chat_completions"} else "completions"
    try:
        response = await client.post(f"{base_url.rstrip('/')}/{endpoint_path}", json=request.payload)
        latency_ms = (time.perf_counter() - start) * 1000
        raw_json = None
        try:
            raw_json = response.json()
        except json.JSONDecodeError:
            raw_json = {"raw_text": response.text}
        request.end_time = utc_now()
        return request, ResponseRecord(
            request_id=request.request_id,
            http_status=response.status_code,
            latency_ms=latency_ms,
            raw_json=raw_json,
            output_text=extract_output_text(raw_json),
            error=None if response.is_success else response.text,
        )
    except httpx.TimeoutException as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        request.end_time = utc_now()
        return request, ResponseRecord(
            request_id=request.request_id,
            latency_ms=latency_ms,
            error=str(exc) or "request timed out",
            timed_out=True,
        )
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        request.end_time = utc_now()
        return request, ResponseRecord(
            request_id=request.request_id,
            latency_ms=latency_ms,
            error=str(exc),
        )


async def send_streaming_completion(
    client: httpx.AsyncClient,
    base_url: str,
    request: RequestRecord,
) -> tuple[RequestRecord, ResponseRecord]:
    return await send_streaming_openai_request(client, base_url, request, endpoint="completions")


async def send_streaming_openai_request(
    client: httpx.AsyncClient,
    base_url: str,
    request: RequestRecord,
    *,
    endpoint: str = "completions",
) -> tuple[RequestRecord, ResponseRecord]:
    start = time.perf_counter()
    request.start_time = utc_now()
    payload = dict(request.payload)
    payload["stream"] = True
    request.payload = payload
    chunks: list[dict[str, Any]] = []
    text_parts: list[str] = []
    endpoint_path = "chat/completions" if endpoint in {"chat", "chat_completions"} else "completions"
    try:
        async with client.stream("POST", f"{base_url.rstrip('/')}/{endpoint_path}", json=payload) as response:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    chunks.append({"raw_line": data})
                    continue
                chunks.append(chunk)
                text = extract_output_text(chunk)
                if text:
                    text_parts.append(text)
            latency_ms = (time.perf_counter() - start) * 1000
            request.end_time = utc_now()
            return request, ResponseRecord(
                request_id=request.request_id,
                http_status=response.status_code,
                latency_ms=latency_ms,
                raw_json={"stream_chunks": chunks},
                output_text="".join(text_parts),
                error=None if response.is_success else response.reason_phrase,
            )
    except httpx.TimeoutException as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        request.end_time = utc_now()
        return request, ResponseRecord(
            request_id=request.request_id,
            latency_ms=latency_ms,
            error=str(exc) or "streaming request timed out",
            timed_out=True,
        )
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        request.end_time = utc_now()
        return request, ResponseRecord(
            request_id=request.request_id,
            latency_ms=latency_ms,
            error=str(exc),
        )


async def staggered_completion(
    client: httpx.AsyncClient,
    base_url: str,
    request: RequestRecord,
    delay_s: float,
) -> tuple[RequestRecord, ResponseRecord]:
    if delay_s > 0:
        await asyncio.sleep(delay_s)
    return await send_completion(client, base_url, request)


def evaluate_repeatability(responses: dict[str, ResponseRecord], request_ids: list[str]) -> OracleResult:
    compared = [responses[request_id] for request_id in request_ids]
    errors = [response for response in compared if response.error or response.timed_out or response.http_status != 200]
    if errors:
        return OracleResult(
            oracle_name="repeatability",
            status="fail",
            compared_request_ids=request_ids,
            explanation=f"{len(errors)} repeatability request(s) returned an error, non-200 status, or timeout.",
        )

    outputs = [response.output_text for response in compared]
    if any(output is None for output in outputs):
        return OracleResult(
            oracle_name="repeatability",
            status="inconclusive",
            compared_request_ids=request_ids,
            explanation="At least one repeatability response did not contain extractable completion text.",
        )

    if len(set(outputs)) == 1:
        return OracleResult(
            oracle_name="repeatability",
            status="pass",
            compared_request_ids=request_ids,
            explanation="All deterministic repeatability responses matched exactly.",
        )

    return OracleResult(
        oracle_name="repeatability",
        status="fail",
        compared_request_ids=request_ids,
        explanation="Deterministic repeatability responses differed.",
    )


def evaluate_solo_vs_burst(
    responses: dict[str, ResponseRecord],
    solo_request_id: str,
    burst_target_ids: list[str],
) -> OracleResult:
    compared_ids = [solo_request_id, *burst_target_ids]
    solo = responses[solo_request_id]
    compared = [responses[request_id] for request_id in compared_ids]
    errors = [response for response in compared if response.error or response.timed_out or response.http_status != 200]
    if errors:
        return OracleResult(
            oracle_name="solo_vs_burst",
            status="fail",
            compared_request_ids=compared_ids,
            explanation=f"{len(errors)} solo-vs-burst request(s) returned an error, non-200 status, or timeout.",
        )

    if solo.output_text is None:
        return OracleResult(
            oracle_name="solo_vs_burst",
            status="inconclusive",
            compared_request_ids=compared_ids,
            explanation="Solo baseline did not contain extractable completion text.",
        )

    mismatches = [
        request_id
        for request_id in burst_target_ids
        if responses[request_id].output_text != solo.output_text
    ]
    if not mismatches:
        return OracleResult(
            oracle_name="solo_vs_burst",
            status="pass",
            compared_request_ids=compared_ids,
            explanation="Every burst target output matched the solo baseline exactly.",
        )

    return OracleResult(
        oracle_name="solo_vs_burst",
        status="fail",
        compared_request_ids=compared_ids,
        explanation=f"{len(mismatches)} burst target output(s) differed from the solo baseline.",
    )


def evaluate_timeout(responses: list[ResponseRecord]) -> OracleResult:
    timed_out_ids = [response.request_id for response in responses if response.timed_out]
    if not timed_out_ids:
        return OracleResult(
            oracle_name="timeout",
            status="pass",
            compared_request_ids=[],
            explanation="No request timed out.",
        )
    return OracleResult(
        oracle_name="timeout",
        status="fail",
        compared_request_ids=timed_out_ids,
        explanation=f"{len(timed_out_ids)} request(s) timed out.",
    )


def build_request(
    *,
    request_id: str,
    scenario: str,
    role: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> RequestRecord:
    return RequestRecord(
        request_id=request_id,
        scenario=scenario,
        role=role,
        prompt=prompt,
        payload=completion_payload(model, prompt, max_tokens=max_tokens, seed=seed),
        start_time=utc_now(),
    )


async def run_trace(
    *,
    base_url: str,
    model: str,
    out: Path,
    engine: str = "vllm",
    docker_image: str | None = None,
    server_command: str | None = None,
    seed: int = 42,
    timeout_s: float = 120,
    burst_trials: int = 20,
    burst_size: int = 7,
    stagger_s: float = 0.05,
    skip_health: bool = False,
) -> Trace:
    if not skip_health:
        await check_health(base_url, timeout_s)

    timeout = httpx.Timeout(timeout_s)
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    repeatability_ids: list[str] = []
    burst_target_ids: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        for index in range(3):
            request = build_request(
                request_id=f"repeat-{index + 1}",
                scenario="repeatability",
                role="target",
                model=model,
                prompt=TARGET_PROMPT,
                max_tokens=64,
                seed=seed,
            )
            recorded_request, response = await send_completion(client, base_url, request)
            requests.append(recorded_request)
            responses.append(response)
            repeatability_ids.append(request.request_id)

        solo_request = build_request(
            request_id="solo-baseline",
            scenario="solo_vs_burst",
            role="target",
            model=model,
            prompt=TARGET_PROMPT,
            max_tokens=64,
            seed=seed,
        )
        recorded_request, response = await send_completion(client, base_url, solo_request)
        requests.append(recorded_request)
        responses.append(response)

        for trial in range(1, burst_trials + 1):
            burst_requests = [
                build_request(
                    request_id=f"burst-{trial:02d}-target",
                    scenario="solo_vs_burst",
                    role="target",
                    model=model,
                    prompt=TARGET_PROMPT,
                    max_tokens=64,
                    seed=seed,
                )
            ]
            burst_target_ids.append(burst_requests[0].request_id)

            for distractor_index in range(burst_size):
                prompt = DISTRACTOR_PROMPTS[distractor_index % len(DISTRACTOR_PROMPTS)]
                max_tokens = [16, 32, 64, 96, 128, 192, 256][distractor_index % 7]
                burst_requests.append(
                    build_request(
                        request_id=f"burst-{trial:02d}-distractor-{distractor_index + 1}",
                        scenario="solo_vs_burst",
                        role="distractor",
                        model=model,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        seed=seed + distractor_index + 1,
                    )
                )

            tasks = [
                staggered_completion(client, base_url, request, delay_s=index * stagger_s)
                for index, request in enumerate(burst_requests)
            ]
            for recorded_request, response in await asyncio.gather(*tasks):
                requests.append(recorded_request)
                responses.append(response)

    response_by_id = {response.request_id: response for response in responses}
    oracle_results = [
        evaluate_repeatability(response_by_id, repeatability_ids),
        evaluate_solo_vs_burst(response_by_id, "solo-baseline", burst_target_ids),
        evaluate_timeout(responses),
    ]

    trace = Trace(
        run_id=str(uuid.uuid4()),
        created_at=utc_now(),
        target=TargetInfo(
            engine=engine,
            model=model,
            base_url=base_url,
            server_command=server_command,
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
        ),
        environment=collect_environment(),
        scenario=ScenarioInfo(
            oracle_name="repeatability+solo_vs_burst+timeout",
            parameters={
                "temperature": 0,
                "top_p": 1,
                "seed": seed,
                "repeatability_runs": 3,
                "burst_trials": burst_trials,
                "burst_size": burst_size,
                "stagger_s": stagger_s,
                "timeout_s": timeout_s,
            },
            trial_count=burst_trials,
        ),
        requests=requests,
        responses=responses,
        oracle_results=oracle_results,
        manifest=ManifestInfo(
            inferno_git_sha=git_sha(Path(__file__).resolve().parents[2]),
            engine_version=None,
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
            server_command=server_command,
            model_id=model,
            server_flags={
                "temperature": 0,
                "top_p": 1,
                "seed": seed,
            },
            metadata={
                "harness": "day1",
            },
        ),
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return trace
