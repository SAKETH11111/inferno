from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from .environment import collect_environment, docker_digest, docker_inspect, git_sha, hf_cached_file_hashes
from .matrix_config import MatrixCellConfig, load_matrix_config
from .matrix_oracles import MatrixOracleExecution, run_cell_oracle
from .models import ManifestInfo
from .runner import utc_now


def _is_local_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _all_urls_local(urls: dict[str, str]) -> bool:
    if not urls:
        return True
    return all(_is_local_url(value) for value in urls.values())


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    text = "\n".join(json.dumps(item, ensure_ascii=False) for item in items)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def _resolve_logs(cell: MatrixCellConfig, cell_dir: Path) -> list[str]:
    if not cell.logs:
        return []
    logs_dir = cell_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    copied: list[str] = []
    for index, source in enumerate(cell.logs):
        src = Path(source).expanduser()
        if not src.exists():
            continue
        target = logs_dir / f"log_{index + 1:02d}_{src.name}"
        target.write_bytes(src.read_bytes())
        copied.append(str(target.resolve()))
    return copied


def _write_snapshot(path: Path, text: str | None) -> str | None:
    if not text:
        return None
    path.write_text(text, encoding="utf-8")
    return str(path.resolve())


async def _capture_metrics(cell: MatrixCellConfig, cell_dir: Path) -> dict[str, str]:
    metrics_dir = cell_dir / "metrics"
    captured: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
        for key, value in sorted(cell.urls.items()):
            parsed = urlparse(value)
            path = parsed.path.rstrip("/")
            if path.endswith("/v1"):
                path = path[: -len("/v1")]
            metrics_url = urlunparse(parsed._replace(path=f"{path}/metrics", params="", query="", fragment=""))
            try:
                response = await client.get(metrics_url)
            except httpx.HTTPError:
                continue
            if response.status_code != 200:
                continue
            metrics_dir.mkdir(exist_ok=True)
            path = metrics_dir / f"{key}.txt"
            path.write_text(response.text, encoding="utf-8")
            captured[key] = str(path.resolve())
    return captured


def _capture_manifest_snapshots(
    *,
    cell: MatrixCellConfig,
    cell_dir: Path,
    environment_text: dict[str, str | None],
    docker_image: str | None,
) -> dict[str, str]:
    snapshot_dir = cell_dir / "snapshots"
    snapshot_dir.mkdir(exist_ok=True)
    snapshots: dict[str, str] = {}
    for name, text in environment_text.items():
        path = _write_snapshot(snapshot_dir / f"{name}.txt", text)
        if path:
            snapshots[name] = path
    inspect = docker_inspect(docker_image)
    inspect_path = _write_snapshot(snapshot_dir / "docker_inspect.json", inspect)
    if inspect_path:
        snapshots["docker_inspect"] = inspect_path
    return snapshots


def _candidate_bundle_for_cell(
    *,
    run_root: Path,
    cell: MatrixCellConfig,
    cell_payload: dict[str, Any],
    requests_path: Path,
    responses_path: Path,
) -> str | None:
    if cell_payload.get("status") not in {"fail", "flaky"}:
        return None
    bundle_root = run_root / "_finding_candidates" / cell.id
    bundle_root.mkdir(parents=True, exist_ok=True)
    (bundle_root / "trace.json").write_text(json.dumps(cell_payload, indent=2), encoding="utf-8")
    (bundle_root / "requests.jsonl").write_text(requests_path.read_text(encoding="utf-8"), encoding="utf-8")
    (bundle_root / "responses.jsonl").write_text(responses_path.read_text(encoding="utf-8"), encoding="utf-8")

    urls = cell_payload.get("cell", {}).get("urls", {})
    readme = [
        f"# Candidate Finding: {cell.id}",
        "",
        "This bundle was exported automatically by the Inferno correctness harness.",
        "",
        f"- Status: `{cell_payload.get('status')}`",
        f"- Oracle: `{cell.oracle}`",
        f"- Engine: `{cell.engine}`",
        f"- Model: `{cell.model}`",
        "",
        "This is a candidate bundle. Reduction is not guaranteed to be complete.",
        "",
        "## Repro Inputs",
        f"- Requests: `requests.jsonl`",
        f"- Responses: `responses.jsonl`",
        f"- Cell trace: `trace.json`",
        "",
        "## Endpoint Hints",
    ]
    for key, value in sorted(urls.items()):
        readme.append(f"- `{key}`: `{value}`")
    readme.extend(
        [
            "",
            "## Next Step",
            "Apply reducer/minimizer before posting maintainer-facing artifacts.",
            "",
        ]
    )
    (bundle_root / "README.md").write_text("\n".join(readme), encoding="utf-8")

    # Prefix-cache-like cells get a tiny runnable probe skeleton.
    if cell.oracle == "prefix_cache":
        repro = """#!/usr/bin/env python3
import argparse
import json
import urllib.request

def call(url, payload):
    req = urllib.request.Request(url.rstrip("/") + "/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode())
    return body["choices"][0]["text"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pc-base-url", required=True)
    parser.add_argument("--nopc-base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=4)
    args = parser.parse_args()
    payload = {"model": args.model, "prompt": args.prompt, "temperature": 0, "top_p": 1, "seed": args.seed, "max_tokens": args.max_tokens}
    baseline = call(args.nopc_base_url, payload)
    cold = call(args.pc_base_url, payload)
    warm = call(args.pc_base_url, payload)
    print("no prefix cache:", repr(baseline))
    print("prefix cold:", repr(cold))
    print("prefix warm:", repr(warm))
    raise SystemExit(1 if warm != baseline else 0)

if __name__ == "__main__":
    main()
"""
        repro_path = bundle_root / "repro.py"
        repro_path.write_text(repro, encoding="utf-8")
        repro_path.chmod(0o755)

    (bundle_root / "terminal_demo.txt").write_text(
        "Fill this with a captured terminal run once the candidate is reduced and replayed.\n",
        encoding="utf-8",
    )
    return str(bundle_root.resolve())


def _status_from_disabled(cell: MatrixCellConfig) -> MatrixOracleExecution:
    return MatrixOracleExecution(
        status="disabled",
        explanation="Cell is disabled in matrix config.",
        oracle_result=None,
    )


async def run_matrix(
    *,
    config_path: Path,
    out: Path,
    only_local: bool = False,
    skip_disabled: bool = False,
    timeout_s: float = 120,
) -> list[Path]:
    config = load_matrix_config(config_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "_config_snapshot.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    current_git_sha = git_sha(repo_root)
    cell_outputs: list[Path] = []

    for cell in config.cells:
        if skip_disabled and not cell.enabled:
            continue
        cell_dir = out / cell.id
        cell_dir.mkdir(parents=True, exist_ok=True)

        if not cell.enabled:
            execution = _status_from_disabled(cell)
        elif only_local and not _all_urls_local(cell.urls):
            execution = MatrixOracleExecution(
                status="skipped",
                explanation="Cell skipped by --only-local because one or more URLs are non-local.",
                oracle_result=None,
            )
        else:
            execution = await run_cell_oracle(cell, timeout_s)

        requests_path = cell_dir / "requests.jsonl"
        responses_path = cell_dir / "responses.jsonl"
        _write_jsonl(requests_path, [request.model_dump() for request in execution.requests])
        _write_jsonl(responses_path, [response.model_dump() for response in execution.responses])

        logs = _resolve_logs(cell, cell_dir)
        environment = collect_environment()
        environment_path = cell_dir / "environment.json"
        environment_path.write_text(environment.model_dump_json(indent=2), encoding="utf-8")
        docker_image = cell.server.get("docker_image") if isinstance(cell.server, dict) else None
        docker_digest_value = docker_digest(docker_image) if isinstance(docker_image, str) else None
        model_revision = cell.parameters.get("model_revision") if isinstance(cell.parameters.get("model_revision"), str) else None
        model_hashes = hf_cached_file_hashes(cell.model, revision=model_revision)
        model_snapshot_path = cell_dir / "model_snapshot.json"
        model_snapshot_path.write_text(json.dumps(model_hashes, indent=2), encoding="utf-8")
        metrics = await _capture_metrics(cell, cell_dir)
        snapshots = _capture_manifest_snapshots(
            cell=cell,
            cell_dir=cell_dir,
            environment_text={
                "nvidia_smi": environment.nvidia_smi,
                "nvidia_smi_q": environment.nvidia_smi_q,
                "docker_info": environment.docker_info,
                "engine_collect_env": environment.engine_collect_env,
            },
            docker_image=docker_image if isinstance(docker_image, str) else None,
        )
        config_hash = model_hashes.get("files", {}).get("config.json", {}).get("sha256")
        tokenizer_config_hash = model_hashes.get("files", {}).get("tokenizer_config.json", {}).get("sha256")
        tokenizer_json_hash = model_hashes.get("files", {}).get("tokenizer.json", {}).get("sha256")
        manifest = ManifestInfo(
            inferno_git_sha=current_git_sha,
            hardware_label=cell.hardware_label,
            engine_version=cell.engine_version or str(cell.server.get("version")) if isinstance(cell.server, dict) and cell.server.get("version") else cell.engine_version,
            docker_image=docker_image if isinstance(docker_image, str) else None,
            docker_image_digest=docker_digest_value,
            server_command=str(cell.server.get("command")) if isinstance(cell.server, dict) and cell.server.get("command") else None,
            server_flags=cell.server.get("flags") if isinstance(cell.server, dict) and isinstance(cell.server.get("flags"), dict) else {},
            model_id=cell.model,
            model_revision=model_revision,
            model_config_sha256=config_hash if isinstance(config_hash, str) else None,
            tokenizer_config_sha256=tokenizer_config_hash if isinstance(tokenizer_config_hash, str) else None,
            tokenizer_json_sha256=tokenizer_json_hash if isinstance(tokenizer_json_hash, str) else None,
            logs=logs,
            environment_snapshot=snapshots,
            metadata={
                "config_name": config.name,
                "prompt_family": cell.prompt_family,
                "prompt_note": execution.prompt_note,
                "metrics": metrics,
            },
        )

        payload = {
            "schema_version": "inferno.matrix.cell.v1",
            "cell_run_id": str(uuid.uuid4()),
            "created_at": utc_now(),
            "status": execution.status,
            "explanation": execution.explanation,
            "cell": cell.model_dump(),
            "manifest": manifest.model_dump(),
            "environment": environment.model_dump(),
            "oracle_result": execution.oracle_result.model_dump() if execution.oracle_result else None,
            "request_count": len(execution.requests),
            "response_count": len(execution.responses),
            "artifacts": {
                "requests_jsonl": str(requests_path.resolve()),
                "responses_jsonl": str(responses_path.resolve()),
                "environment_json": str(environment_path.resolve()),
                "model_snapshot_json": str(model_snapshot_path.resolve()),
                "snapshots": snapshots,
                "metrics": metrics,
                "logs": logs,
            },
            "metadata": execution.metadata,
        }
        bundle_path = _candidate_bundle_for_cell(
            run_root=out,
            cell=cell,
            cell_payload=payload,
            requests_path=requests_path,
            responses_path=responses_path,
        )
        if bundle_path:
            payload["artifacts"]["candidate_bundle"] = bundle_path
        cell_json_path = cell_dir / "cell.json"
        cell_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        cell_outputs.append(cell_json_path)

    return cell_outputs


def _load_cell_payloads(run_dir: Path) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("*/cell.json")):
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    return payloads


def summarize_matrix(
    *,
    run_dir: Path,
    out: Path,
    candidates_out: Path | None = Path("reports/finding_candidates.md"),
) -> tuple[Path, Path | None]:
    payloads = _load_cell_payloads(run_dir)
    status_counts: dict[str, int] = {}
    for payload in payloads:
        status = str(payload.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1

    lines = [
        "# Sprint 2 Matrix Report",
        "",
        "This matrix summarizes Inferno correctness harness cell outcomes for inference reliability checks.",
        "",
        "## Status Counts",
        "",
    ]
    for status in sorted(status_counts):
        lines.append(f"- `{status}`: {status_counts[status]}")
    if not status_counts:
        lines.append("- No cells found.")

    lines.extend(
        [
            "",
            "## Cell Results",
            "",
            "| Cell | Engine | Model | Hardware | Oracle | Status | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for payload in payloads:
        cell = payload.get("cell", {})
        lines.append(
            "| "
            + f"`{cell.get('id', 'unknown')}` | `{cell.get('engine', 'unknown')}` | `{cell.get('model', 'unknown')}` | "
            + f"`{cell.get('hardware_label') or 'unspecified'}` | `{cell.get('oracle', 'unknown')}` | "
            + f"`{payload.get('status', 'unknown')}` | {payload.get('explanation', '')} |"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if candidates_out is None:
        return out, None

    def _is_smoke_payload(payload: dict[str, Any]) -> bool:
        cell = payload.get("cell", {})
        return (
            str(cell.get("engine", "")).lower() == "fake"
            or str(cell.get("engine_version", "")).lower() == "smoke"
            or str(cell.get("hardware_label", "")).lower() == "local-smoke"
        )

    candidate_lines = [
        "# Finding Candidates",
        "",
        "This report lists candidate findings produced by differential serving oracles.",
        "",
        "## Failed Cells Requiring Reduction",
        "",
    ]
    failed_candidates = [payload for payload in payloads if payload.get("status") == "fail" and not _is_smoke_payload(payload)]
    if not failed_candidates:
        candidate_lines.append("- No non-smoke failed cells in this run set.")
    for payload in failed_candidates:
        cell = payload.get("cell", {})
        bundle = payload.get("artifacts", {}).get("candidate_bundle")
        candidate_lines.append(
            f"- `{cell.get('id')}` `{cell.get('engine')}` `{cell.get('oracle')}` `{cell.get('model')}`: "
            f"{payload.get('explanation')} "
            + (f"Bundle: `{bundle}`" if bundle else "")
        )

    candidate_lines.extend(["", "## Smoke Failures Not Maintainer-Ready", ""])
    smoke_failures = [payload for payload in payloads if payload.get("status") == "fail" and _is_smoke_payload(payload)]
    if not smoke_failures:
        candidate_lines.append("- No smoke-only failures in this run set.")
    for payload in smoke_failures:
        cell = payload.get("cell", {})
        candidate_lines.append(
            f"- `{cell.get('id')}` `{cell.get('engine')}` `{cell.get('oracle')}`: {payload.get('explanation')}"
        )

    candidate_lines.extend(["", "## Flaky Or Inconclusive", ""])
    flaky_candidates = [payload for payload in payloads if payload.get("status") in {"flaky", "inconclusive"}]
    if not flaky_candidates:
        candidate_lines.append("- No flaky or inconclusive cells in this run set.")
    for payload in flaky_candidates:
        cell = payload.get("cell", {})
        candidate_lines.append(
            f"- `{cell.get('id')}` status `{payload.get('status')}`: {payload.get('explanation')}"
        )

    candidate_lines.extend(["", "## Setup-Failed", ""])
    setup_failed = [payload for payload in payloads if payload.get("status") == "setup-failed"]
    if not setup_failed:
        candidate_lines.append("- No setup-failed cells in this run set.")
    for payload in setup_failed:
        cell = payload.get("cell", {})
        candidate_lines.append(f"- `{cell.get('id')}`: {payload.get('explanation')}")

    candidate_lines.extend(["", "## Disabled Or Skipped", ""])
    disabled_or_skipped = [payload for payload in payloads if payload.get("status") in {"disabled", "skipped"}]
    if not disabled_or_skipped:
        candidate_lines.append("- No disabled or skipped cells in this run set.")
    for payload in disabled_or_skipped:
        cell = payload.get("cell", {})
        candidate_lines.append(f"- `{cell.get('id')}` status `{payload.get('status')}`: {payload.get('explanation')}")

    candidates_out.parent.mkdir(parents=True, exist_ok=True)
    candidates_out.write_text("\n".join(candidate_lines) + "\n", encoding="utf-8")
    return out, candidates_out


def run_matrix_sync(
    *,
    config_path: Path,
    out: Path,
    only_local: bool = False,
    skip_disabled: bool = False,
    timeout_s: float = 120,
) -> list[Path]:
    return asyncio.run(
        run_matrix(
            config_path=config_path,
            out=out,
            only_local=only_local,
            skip_disabled=skip_disabled,
            timeout_s=timeout_s,
        )
    )
