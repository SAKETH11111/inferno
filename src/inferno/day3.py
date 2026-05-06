from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .environment import collect_environment, docker_digest, git_sha
from .models import ManifestInfo, OracleResult, RequestRecord, ResponseRecord, ScenarioInfo, TargetInfo, Trace
from .runner import build_request, check_health, send_completion, utc_now
from .summarize import render_markdown


PINNED_VLLM_IMAGE = "vllm/vllm-openai@sha256:9eff9734a30b6713a8566217d36f8277630fd2d31cec7f0a0292835901a23aa4"
ISSUE_URL = "https://github.com/vllm-project/vllm/issues/5543"


@dataclass
class ProbeResult:
    requests: list[RequestRecord]
    responses: list[ResponseRecord]
    reproduced: bool
    cold_matches_baseline: bool
    outputs: dict[str, str | None]
    errors: list[str]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompt_from_trace(source: Path, prompt_index: int) -> tuple[str, str, int, int]:
    data = json.loads(source.read_text(encoding="utf-8"))
    request_id = f"prefix-nopc-{prompt_index:02d}"
    requests = {request["request_id"]: request for request in data["requests"]}
    if request_id not in requests:
        raise ValueError(f"{source} does not contain request {request_id}")
    request = requests[request_id]
    payload = request["payload"]
    return request["prompt"], payload["model"], int(payload.get("max_tokens", 4)), int(payload.get("seed", 42))


async def probe_prefix_cache(
    *,
    client: httpx.AsyncClient,
    pc_base_url: str,
    nopc_base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    label: str,
) -> ProbeResult:
    request_specs = [
        (f"{label}-nopc", nopc_base_url, "nopc"),
        (f"{label}-pc-cold", pc_base_url, "pc_cold"),
        (f"{label}-pc-warm", pc_base_url, "pc_warm"),
    ]
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    for request_id, base_url, role in request_specs:
        request = build_request(
            request_id=request_id,
            scenario="prefix_cache_minimal_repro",
            role=role,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            seed=seed,
        )
        recorded_request, response = await send_completion(client, base_url, request)
        requests.append(recorded_request)
        responses.append(response)

    response_by_id = {response.request_id: response for response in responses}
    outputs = {
        role: response_by_id[request_id].output_text
        for request_id, _, role in request_specs
    }
    errors = [
        f"{response.request_id}: {response.error or response.http_status}"
        for response in responses
        if response.error or response.timed_out or response.http_status != 200
    ]
    baseline = outputs["nopc"]
    cold = outputs["pc_cold"]
    warm = outputs["pc_warm"]
    cold_matches_baseline = baseline is not None and cold == baseline
    reproduced = baseline is not None and warm is not None and warm != baseline and not errors
    return ProbeResult(
        requests=requests,
        responses=responses,
        reproduced=reproduced,
        cold_matches_baseline=cold_matches_baseline,
        outputs=outputs,
        errors=errors,
    )


async def reduce_prompt(
    *,
    client: httpx.AsyncClient,
    pc_base_url: str,
    nopc_base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> tuple[str, list[dict[str, Any]]]:
    current = prompt
    history: list[dict[str, Any]] = []
    tested: set[tuple[str, int]] = set()
    attempt = 0
    chunk_sizes = [256, 128, 64, 32, 16, 8, 4, 2, 1]

    for chunk_size in chunk_sizes:
        position = 0
        while position < len(current):
            candidate = current[:position] + current[position + chunk_size :]
            if not candidate:
                position += chunk_size
                continue
            key = (candidate, max_tokens)
            if key in tested:
                position += chunk_size
                continue
            tested.add(key)
            attempt += 1
            result = await probe_prefix_cache(
                client=client,
                pc_base_url=pc_base_url,
                nopc_base_url=nopc_base_url,
                model=model,
                prompt=candidate,
                max_tokens=max_tokens,
                seed=seed,
                label=f"reduce-{attempt:04d}",
            )
            accepted = result.reproduced and result.cold_matches_baseline
            history.append(
                {
                    "attempt": attempt,
                    "chunk_size": chunk_size,
                    "position": position,
                    "candidate_len": len(candidate),
                    "accepted": accepted,
                    "reproduced": result.reproduced,
                    "cold_matches_baseline": result.cold_matches_baseline,
                    "outputs": result.outputs,
                    "errors": result.errors,
                }
            )
            if accepted:
                current = candidate
            else:
                position += chunk_size
    return current, history


async def reduce_max_tokens(
    *,
    client: httpx.AsyncClient,
    pc_base_url: str,
    nopc_base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> tuple[int, list[dict[str, Any]]]:
    current = max_tokens
    history: list[dict[str, Any]] = []
    for candidate in range(1, max_tokens):
        result = await probe_prefix_cache(
            client=client,
            pc_base_url=pc_base_url,
            nopc_base_url=nopc_base_url,
            model=model,
            prompt=prompt,
            max_tokens=candidate,
            seed=seed,
            label=f"maxtok-{candidate}",
        )
        accepted = result.reproduced and result.cold_matches_baseline
        history.append(
            {
                "candidate_max_tokens": candidate,
                "accepted": accepted,
                "reproduced": result.reproduced,
                "cold_matches_baseline": result.cold_matches_baseline,
                "outputs": result.outputs,
                "errors": result.errors,
            }
        )
        if accepted:
            current = candidate
            break
    return current, history


async def confirm_candidate(
    *,
    client: httpx.AsyncClient,
    pc_base_url: str,
    nopc_base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    trials: int,
) -> tuple[list[RequestRecord], list[ResponseRecord], list[dict[str, Any]], int]:
    requests: list[RequestRecord] = []
    responses: list[ResponseRecord] = []
    trial_results: list[dict[str, Any]] = []
    reproduced_count = 0
    for trial in range(1, trials + 1):
        result = await probe_prefix_cache(
            client=client,
            pc_base_url=pc_base_url,
            nopc_base_url=nopc_base_url,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            seed=seed,
            label=f"confirm-{trial}",
        )
        requests.extend(result.requests)
        responses.extend(result.responses)
        if result.reproduced:
            reproduced_count += 1
        trial_results.append(
            {
                "trial": trial,
                "reproduced": result.reproduced,
                "cold_matches_baseline": result.cold_matches_baseline,
                "outputs": result.outputs,
                "errors": result.errors,
            }
        )
    return requests, responses, trial_results, reproduced_count


def make_oracle_result(
    *,
    requests: list[RequestRecord],
    reproduced_count: int,
    trials: int,
) -> OracleResult:
    status = "fail" if reproduced_count >= 2 else "pass"
    return OracleResult(
        oracle_name="prefix_cache_minimized_repro",
        status=status,
        compared_request_ids=[request.request_id for request in requests],
        explanation=(
            f"Prefix-cache mismatch reproduced in {reproduced_count}/{trials} confirmation trials."
            if status == "fail"
            else f"Prefix-cache mismatch did not reproduce enough times ({reproduced_count}/{trials})."
        ),
    )


def write_repro_py(path: Path, *, prompt: str, model: str, max_tokens: int, seed: int) -> None:
    script = f'''#!/usr/bin/env python3
import argparse
import json
import sys
import urllib.error
import urllib.request

PROMPT = {prompt!r}


def complete(base_url, model, prompt, max_tokens, seed):
    payload = {{
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
    }}
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=data,
        headers={{"Content-Type": "application/json"}},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pc-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--nopc-base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default={model!r})
    parser.add_argument("--max-tokens", type=int, default={max_tokens})
    parser.add_argument("--seed", type=int, default={seed})
    args = parser.parse_args()

    print(f"prompt length: {{len(PROMPT)}}")
    print(f"prompt sha256: {{__import__('hashlib').sha256(PROMPT.encode()).hexdigest()}}")
    nopc = complete(args.nopc_base_url, args.model, PROMPT, args.max_tokens, args.seed)
    pc_cold = complete(args.pc_base_url, args.model, PROMPT, args.max_tokens, args.seed)
    pc_warm = complete(args.pc_base_url, args.model, PROMPT, args.max_tokens, args.seed)

    print(f"no prefix cache: {{nopc!r}}")
    print(f"prefix cache first: {{pc_cold!r}}")
    print(f"prefix cache warmed: {{pc_warm!r}}")

    if pc_warm != nopc:
        print("BUG REPRODUCED: warmed prefix-cache output differs from no-prefix-cache output")
        return 1
    print("No mismatch reproduced")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as exc:
        print(f"request failed: {{exc}}", file=sys.stderr)
        raise SystemExit(2)
'''
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def write_compose(path: Path, *, model: str) -> None:
    path.write_text(
        textwrap.dedent(
            f"""\
            services:
              vllm-pc:
                image: {PINNED_VLLM_IMAGE}
                command:
                  - --model
                  - {model}
                  - --generation-config
                  - vllm
                  - --seed
                  - "42"
                  - --dtype
                  - auto
                  - --max-model-len
                  - "4096"
                  - --gpu-memory-utilization
                  - "0.22"
                ports:
                  - "8000:8000"
                volumes:
                  - ~/.cache/huggingface:/root/.cache/huggingface
                ipc: host
                gpus: all

              vllm-nopc:
                image: {PINNED_VLLM_IMAGE}
                command:
                  - --model
                  - {model}
                  - --generation-config
                  - vllm
                  - --seed
                  - "42"
                  - --dtype
                  - auto
                  - --max-model-len
                  - "4096"
                  - --gpu-memory-utilization
                  - "0.22"
                  - --no-enable-prefix-caching
                ports:
                  - "8001:8000"
                volumes:
                  - ~/.cache/huggingface:/root/.cache/huggingface
                ipc: host
                gpus: all
            """
        ),
        encoding="utf-8",
    )


def write_readme(
    path: Path,
    *,
    trace: Trace,
    prompt: str,
    max_tokens: int,
    confirmation: list[dict[str, Any]],
) -> None:
    first = confirmation[0] if confirmation else {"outputs": {}}
    outputs = first.get("outputs", {})
    path.write_text(
        textwrap.dedent(
            f"""\
            # vLLM Prefix-Cache Minimal Repro

            This bundle reproduces a deterministic prefix-cache output mismatch found by Inferno.

            - Engine: `{trace.target.engine}`
            - Model: `{trace.target.model}`
            - Docker image: `{PINNED_VLLM_IMAGE}`
            - Related public issue: [{ISSUE_URL}]({ISSUE_URL})
            - Prompt length: `{len(prompt)}`
            - Prompt SHA-256: `{sha256_text(prompt)}`
            - `max_tokens`: `{max_tokens}`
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

            `repro.py` exits with code `1` when the bug reproduces.

            ## Observed In Confirmation

            - No prefix cache: `{outputs.get("nopc")}`
            - Prefix cache first request: `{outputs.get("pc_cold")}`
            - Prefix cache warmed request: `{outputs.get("pc_warm")}`

            The expected invariant is that deterministic serving with the same model,
            prompt, seed, and sampling parameters should not change solely because
            prefix caching has warmed.

            ## Files

            - `trace.json`: minimized Inferno trace
            - `repro.py`: standalone repro script using only Python stdlib
            - `docker-compose.yml`: two vLLM servers, prefix cache on/off
            - `terminal_demo.txt`: captured repro script output
            - `server_logs/`: vLLM logs from the confirming run, when available
            """
        ),
        encoding="utf-8",
    )


def write_bundle(
    *,
    bundle: Path,
    trace: Trace,
    prompt: str,
    model: str,
    max_tokens: int,
    seed: int,
    pc_base_url: str,
    nopc_base_url: str,
    pc_log: Path | None,
    nopc_log: Path | None,
) -> None:
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "trace.json").write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    (bundle / "summary.md").write_text(render_markdown(trace), encoding="utf-8")
    write_repro_py(bundle / "repro.py", prompt=prompt, model=model, max_tokens=max_tokens, seed=seed)
    write_compose(bundle / "docker-compose.yml", model=model)
    write_readme(
        bundle / "README.md",
        trace=trace,
        prompt=prompt,
        max_tokens=max_tokens,
        confirmation=trace.scenario.parameters.get("confirmation_trials", []),
    )
    logs_dir = bundle / "server_logs"
    logs_dir.mkdir(exist_ok=True)
    if pc_log and pc_log.exists():
        shutil.copy2(pc_log, logs_dir / "vllm_pc.log")
    if nopc_log and nopc_log.exists():
        shutil.copy2(nopc_log, logs_dir / "vllm_nopc.log")
    if not any(logs_dir.iterdir()):
        (logs_dir / "README.md").write_text(
            "Server logs were not provided to the exporter. Capture them with docker logs.\n",
            encoding="utf-8",
        )

    demo = subprocess.run(
        [
            sys.executable,
            str(bundle / "repro.py"),
            "--pc-base-url",
            pc_base_url,
            "--nopc-base-url",
            nopc_base_url,
            "--model",
            model,
            "--max-tokens",
            str(max_tokens),
            "--seed",
            str(seed),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    (bundle / "terminal_demo.txt").write_text(
        f"$ python3 repro.py --pc-base-url {pc_base_url} --nopc-base-url {nopc_base_url}\n"
        f"exit_code={demo.returncode}\n\n"
        f"{demo.stdout}"
        f"{demo.stderr}",
        encoding="utf-8",
    )


async def run_day3(
    *,
    source: Path,
    prompt_index: int,
    out: Path,
    bundle: Path,
    pc_base_url: str,
    nopc_base_url: str,
    model: str | None = None,
    docker_image: str | None = "vllm/vllm-openai:latest",
    timeout_s: float = 120,
    confirmation_trials: int = 3,
    pc_log: Path | None = None,
    nopc_log: Path | None = None,
    skip_health: bool = False,
) -> Trace:
    source_prompt, source_model, source_max_tokens, seed = load_prompt_from_trace(source, prompt_index)
    model = model or source_model
    if not skip_health:
        await check_health(pc_base_url, timeout_s)
        await check_health(nopc_base_url, timeout_s)

    timeout = httpx.Timeout(timeout_s)
    async with httpx.AsyncClient(timeout=timeout) as client:
        original = await probe_prefix_cache(
            client=client,
            pc_base_url=pc_base_url,
            nopc_base_url=nopc_base_url,
            model=model,
            prompt=source_prompt,
            max_tokens=source_max_tokens,
            seed=seed,
            label="original",
        )
        reduced_prompt = source_prompt
        prompt_history: list[dict[str, Any]] = []
        max_token_history: list[dict[str, Any]] = []
        reduced_max_tokens = source_max_tokens
        if original.reproduced:
            reduced_prompt, prompt_history = await reduce_prompt(
                client=client,
                pc_base_url=pc_base_url,
                nopc_base_url=nopc_base_url,
                model=model,
                prompt=source_prompt,
                max_tokens=source_max_tokens,
                seed=seed,
            )
            reduced_max_tokens, max_token_history = await reduce_max_tokens(
                client=client,
                pc_base_url=pc_base_url,
                nopc_base_url=nopc_base_url,
                model=model,
                prompt=reduced_prompt,
                max_tokens=source_max_tokens,
                seed=seed,
            )
        confirm_requests, confirm_responses, confirmation, reproduced_count = await confirm_candidate(
            client=client,
            pc_base_url=pc_base_url,
            nopc_base_url=nopc_base_url,
            model=model,
            prompt=reduced_prompt,
            max_tokens=reduced_max_tokens,
            seed=seed,
            trials=confirmation_trials,
        )

    oracle = make_oracle_result(
        requests=confirm_requests,
        reproduced_count=reproduced_count,
        trials=confirmation_trials,
    )
    trace = Trace(
        schema_version="inferno.day3.v1",
        run_id=str(uuid.uuid4()),
        created_at=utc_now(),
        target=TargetInfo(
            engine="vllm",
            model=model,
            base_url=pc_base_url,
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
        ),
        environment=collect_environment(),
        scenario=ScenarioInfo(
            oracle_name="prefix_cache_minimized_repro",
            trial_count=confirmation_trials,
            parameters={
                "source_trace": str(source),
                "source_prompt_index": prompt_index,
                "source_prompt_sha256": sha256_text(source_prompt),
                "source_prompt_len": len(source_prompt),
                "original_reproduced": original.reproduced,
                "original_cold_matches_baseline": original.cold_matches_baseline,
                "original_outputs": original.outputs,
                "pc_base_url": pc_base_url,
                "nopc_base_url": nopc_base_url,
                "prompt": reduced_prompt,
                "prompt_sha256": sha256_text(reduced_prompt),
                "prompt_len": len(reduced_prompt),
                "max_tokens": reduced_max_tokens,
                "seed": seed,
                "confirmation_reproduced_count": reproduced_count,
                "confirmation_trials": confirmation,
                "prompt_reduction_history": prompt_history,
                "max_token_reduction_history": max_token_history,
                "flaky": reproduced_count < confirmation_trials,
            },
        ),
        requests=confirm_requests,
        responses=confirm_responses,
        oracle_results=[oracle],
        manifest=ManifestInfo(
            inferno_git_sha=git_sha(Path(__file__).resolve().parents[2]),
            docker_image=docker_image,
            docker_image_digest=docker_digest(docker_image),
            model_id=model,
            server_flags={
                "temperature": 0,
                "top_p": 1,
                "seed": seed,
                "max_tokens": reduced_max_tokens,
            },
            metadata={
                "harness": "day3",
                "pc_base_url": pc_base_url,
                "nopc_base_url": nopc_base_url,
                "source_trace": str(source),
                "prompt_index": prompt_index,
            },
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    write_bundle(
        bundle=bundle,
        trace=trace,
        prompt=reduced_prompt,
        model=model,
        max_tokens=reduced_max_tokens,
        seed=seed,
        pc_base_url=pc_base_url,
        nopc_base_url=nopc_base_url,
        pc_log=pc_log,
        nopc_log=nopc_log,
    )
    return trace
