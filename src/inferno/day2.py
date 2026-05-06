from __future__ import annotations

import asyncio
import random
import string
import uuid
from pathlib import Path

import httpx

from .environment import collect_environment, docker_digest, git_sha
from .models import ManifestInfo, OracleResult, RequestRecord, ResponseRecord, ScenarioInfo, TargetInfo, Trace
from .prompts import DISTRACTOR_PROMPTS, TARGET_PROMPT
from .runner import (
    build_request,
    check_health,
    evaluate_solo_vs_burst,
    evaluate_timeout,
    send_completion,
    send_streaming_completion,
    staggered_completion,
    utc_now,
)


ISSUE_25194_PROMPT = "\n".join(
    ["vLLM is a high-throughput and memory-efficient inference and serving engine for LLMs."] * 96
) + "\n"


def issue_5543_prompts() -> list[str]:
    rng = random.Random(0)
    alphabet = string.ascii_lowercase + string.digits
    return ["".join(rng.choices(alphabet, k=512)) for _ in range(16)]


def by_id(responses: list[ResponseRecord]) -> dict[str, ResponseRecord]:
    return {response.request_id: response for response in responses}


def equality_oracle(
    *,
    oracle_name: str,
    responses: dict[str, ResponseRecord],
    groups: list[list[str]],
    pass_message: str,
    fail_message: str,
) -> OracleResult:
    compared_ids = [request_id for group in groups for request_id in group]
    compared = [responses[request_id] for request_id in compared_ids]
    errors = [response for response in compared if response.error or response.timed_out or response.http_status != 200]
    if errors:
        return OracleResult(
            oracle_name=oracle_name,
            status="fail",
            compared_request_ids=compared_ids,
            explanation=f"{len(errors)} compared request(s) returned an error, non-200 status, or timeout.",
        )

    mismatched_groups = 0
    missing_text = 0
    for group in groups:
        outputs = [responses[request_id].output_text for request_id in group]
        if any(output is None for output in outputs):
            missing_text += 1
            continue
        if len(set(outputs)) != 1:
            mismatched_groups += 1

    if missing_text:
        return OracleResult(
            oracle_name=oracle_name,
            status="inconclusive",
            compared_request_ids=compared_ids,
            explanation=f"{missing_text} comparison group(s) did not contain extractable completion text.",
        )
    if mismatched_groups:
        return OracleResult(
            oracle_name=oracle_name,
            status="fail",
            compared_request_ids=compared_ids,
            explanation=f"{fail_message} Mismatched groups: {mismatched_groups}.",
        )
    return OracleResult(
        oracle_name=oracle_name,
        status="pass",
        compared_request_ids=compared_ids,
        explanation=pass_message,
    )


async def run_completion(
    client: httpx.AsyncClient,
    base_url: str,
    requests: list[RequestRecord],
    responses: list[ResponseRecord],
    request: RequestRecord,
) -> None:
    recorded_request, response = await send_completion(client, base_url, request)
    requests.append(recorded_request)
    responses.append(response)


async def run_day2_trace(
    *,
    base_url: str,
    model: str,
    out: Path,
    nopc_base_url: str | None = None,
    batch_base_url: str | None = None,
    engine: str = "vllm",
    docker_image: str | None = None,
    seed: int = 42,
    timeout_s: float = 120,
    issue25194_runs: int = 20,
    burst_trials: int = 10,
    burst_size: int = 7,
    stagger_s: float = 0.05,
    skip_health: bool = False,
) -> Trace:
    nopc_base_url = nopc_base_url or base_url
    batch_base_url = batch_base_url or base_url

    if not skip_health:
        for url in sorted({base_url, nopc_base_url, batch_base_url}):
            await check_health(url, timeout_s)

    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    oracle_results: list[OracleResult] = []
    timeout = httpx.Timeout(timeout_s)

    issue_prompts = issue_5543_prompts()
    prefix_groups: list[list[str]] = []
    pc_repeat_groups: list[list[str]] = []
    issue5543_groups: list[list[str]] = []
    stream_groups: list[list[str]] = []
    issue25194_ids: list[str] = []
    burst_target_ids: list[str] = []

    async with httpx.AsyncClient(timeout=timeout) as client:
        for index, prompt in enumerate(issue_prompts):
            nopc_id = f"prefix-nopc-{index:02d}"
            pc_first_id = f"prefix-pc-first-{index:02d}"
            pc_second_id = f"prefix-pc-second-{index:02d}"
            for request_id, url in [(nopc_id, nopc_base_url), (pc_first_id, base_url), (pc_second_id, base_url)]:
                await run_completion(
                    client,
                    url,
                    requests,
                    responses,
                    build_request(
                        request_id=request_id,
                        scenario="prefix_cache_differential",
                        role="target",
                        model=model,
                        prompt=prompt,
                        max_tokens=4,
                        seed=seed,
                    ),
                )
            prefix_groups.append([nopc_id, pc_first_id, pc_second_id])
            pc_repeat_groups.append([pc_first_id, pc_second_id])

        for run in range(2):
            for index, prompt in enumerate(issue_prompts):
                nopc_id = f"known5543-run{run + 1}-nopc-{index:02d}"
                pc_id = f"known5543-run{run + 1}-pc-{index:02d}"
                for request_id, url in [(nopc_id, nopc_base_url), (pc_id, base_url)]:
                    await run_completion(
                        client,
                        url,
                        requests,
                        responses,
                        build_request(
                            request_id=request_id,
                            scenario="known_issue_5543_probe",
                            role="target",
                            model=model,
                            prompt=prompt,
                            max_tokens=4,
                            seed=seed,
                        ),
                    )
        for index in range(len(issue_prompts)):
            issue5543_groups.append(
                [
                    f"known5543-run1-nopc-{index:02d}",
                    f"known5543-run2-nopc-{index:02d}",
                    f"known5543-run1-pc-{index:02d}",
                    f"known5543-run2-pc-{index:02d}",
                ]
            )

        stream_prompts = [TARGET_PROMPT, DISTRACTOR_PROMPTS[1], DISTRACTOR_PROMPTS[5]]
        for index, prompt in enumerate(stream_prompts):
            normal_id = f"stream-normal-{index:02d}"
            stream_id = f"stream-streaming-{index:02d}"
            await run_completion(
                client,
                base_url,
                requests,
                responses,
                build_request(
                    request_id=normal_id,
                    scenario="streaming_vs_non_streaming",
                    role="normal",
                    model=model,
                    prompt=prompt,
                    max_tokens=64,
                    seed=seed,
                ),
            )
            streaming_request = build_request(
                request_id=stream_id,
                scenario="streaming_vs_non_streaming",
                role="streaming",
                model=model,
                prompt=prompt,
                max_tokens=64,
                seed=seed,
            )
            recorded_request, response = await send_streaming_completion(client, base_url, streaming_request)
            requests.append(recorded_request)
            responses.append(response)
            stream_groups.append([normal_id, stream_id])

        solo_request = build_request(
            request_id="batch-invariant-solo",
            scenario="batch_invariant_solo_vs_burst",
            role="target",
            model=model,
            prompt=TARGET_PROMPT,
            max_tokens=64,
            seed=seed,
        )
        await run_completion(client, batch_base_url, requests, responses, solo_request)

        for trial in range(1, burst_trials + 1):
            burst_requests = [
                build_request(
                    request_id=f"batch-invariant-burst-{trial:02d}-target",
                    scenario="batch_invariant_solo_vs_burst",
                    role="target",
                    model=model,
                    prompt=TARGET_PROMPT,
                    max_tokens=64,
                    seed=seed,
                )
            ]
            burst_target_ids.append(burst_requests[0].request_id)
            for distractor_index in range(burst_size):
                burst_requests.append(
                    build_request(
                        request_id=f"batch-invariant-burst-{trial:02d}-distractor-{distractor_index + 1}",
                        scenario="batch_invariant_solo_vs_burst",
                        role="distractor",
                        model=model,
                        prompt=DISTRACTOR_PROMPTS[distractor_index % len(DISTRACTOR_PROMPTS)],
                        max_tokens=[16, 32, 64, 96, 128, 192, 256][distractor_index % 7],
                        seed=seed + distractor_index + 1,
                    )
                )
            tasks = [
                staggered_completion(client, batch_base_url, request, delay_s=index * stagger_s)
                for index, request in enumerate(burst_requests)
            ]
            for recorded_request, response in await asyncio.gather(*tasks):
                requests.append(recorded_request)
                responses.append(response)

        for index in range(issue25194_runs):
            request_id = f"known25194-run-{index + 1:02d}"
            issue25194_ids.append(request_id)
            await run_completion(
                client,
                nopc_base_url,
                requests,
                responses,
                build_request(
                    request_id=request_id,
                    scenario="known_issue_25194_probe",
                    role="target",
                    model=model,
                    prompt=ISSUE_25194_PROMPT,
                    max_tokens=64,
                    seed=seed,
                ),
            )

    responses_by_id = by_id(responses)
    oracle_results.extend(
        [
            equality_oracle(
                oracle_name="prefix_cache_repeatability",
                responses=responses_by_id,
                groups=pc_repeat_groups,
                pass_message="Prefix-cache repeated deterministic requests matched exactly.",
                fail_message="Prefix-cache repeated deterministic requests differed.",
            ),
            equality_oracle(
                oracle_name="prefix_cache_on_vs_off",
                responses=responses_by_id,
                groups=prefix_groups,
                pass_message="Prefix-cache on/off deterministic outputs matched exactly.",
                fail_message="Prefix-cache on/off deterministic outputs differed.",
            ),
            equality_oracle(
                oracle_name="streaming_vs_non_streaming",
                responses=responses_by_id,
                groups=stream_groups,
                pass_message="Streaming final text matched non-streaming text exactly.",
                fail_message="Streaming final text differed from non-streaming text.",
            ),
            evaluate_solo_vs_burst(responses_by_id, "batch-invariant-solo", burst_target_ids).model_copy(
                update={"oracle_name": "batch_invariant_solo_vs_burst"}
            ),
            equality_oracle(
                oracle_name="known_issue_5543_probe",
                responses=responses_by_id,
                groups=issue5543_groups,
                pass_message="Issue #5543 probe did not reproduce inconsistent completions.",
                fail_message="Issue #5543 probe found inconsistent completions.",
            ),
            equality_oracle(
                oracle_name="known_issue_25194_probe",
                responses=responses_by_id,
                groups=[issue25194_ids],
                pass_message="Issue #25194 probe did not reproduce repeated-run nondeterminism.",
                fail_message="Issue #25194 probe found repeated-run nondeterminism.",
            ),
            evaluate_timeout(responses),
        ]
    )

    trace = Trace(
        schema_version="inferno.day2.v1",
        run_id=str(uuid.uuid4()),
        created_at=utc_now(),
        target=TargetInfo(
            engine=engine,
            model=model,
            base_url=base_url,
            server_command=None,
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
        ),
        environment=collect_environment(),
        scenario=ScenarioInfo(
            oracle_name="day2_oracles_and_known_issue_probes",
            parameters={
                "pc_base_url": base_url,
                "nopc_base_url": nopc_base_url,
                "batch_base_url": batch_base_url,
                "temperature": 0,
                "top_p": 1,
                "seed": seed,
                "issue5543_prompt_count": len(issue_prompts),
                "issue25194_runs": issue25194_runs,
                "burst_trials": burst_trials,
                "burst_size": burst_size,
                "stagger_s": stagger_s,
                "timeout_s": timeout_s,
            },
            trial_count=len(issue_prompts) + issue25194_runs + burst_trials,
        ),
        requests=requests,
        responses=responses,
        oracle_results=oracle_results,
        manifest=ManifestInfo(
            inferno_git_sha=git_sha(Path(__file__).resolve().parents[2]),
            engine_version=None,
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
            model_id=model,
            server_flags={
                "temperature": 0,
                "top_p": 1,
                "seed": seed,
            },
            metadata={
                "harness": "day2",
                "pc_base_url": base_url,
                "nopc_base_url": nopc_base_url,
                "batch_base_url": batch_base_url,
            },
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return trace
