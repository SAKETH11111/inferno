from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table

from .models import Trace


def load_trace(path: Path) -> Trace:
    return Trace.model_validate_json(path.read_text(encoding="utf-8"))


def render_markdown(trace: Trace) -> str:
    if "day3" in trace.schema_version:
        day_label = "Day 3"
    elif "day2" in trace.schema_version:
        day_label = "Day 2"
    else:
        day_label = "Day 1"
    next_steps = [
        "## Next Attack Surface",
        "",
    ]
    if day_label == "Day 3":
        next_steps.extend(
            [
                "- Share the minimized prefix-cache repro with vLLM maintainers.",
                "- Ask whether maintainers prefer a regression-test PR or a separate issue for the Qwen3 case.",
                "- Generalize the reducer/exporter for the next failing oracle class.",
            ]
        )
    elif day_label == "Day 2":
        next_steps.extend(
            [
                "- Reduce one prefix-cache mismatch to a single-prompt repro.",
                "- Re-run the minimized prompt across fresh vLLM containers to rule out a one-run artifact.",
                "- Export `trace.json`, `repro.py`, `docker-compose.yml`, and a maintainer-facing README.",
                "- Keep the oracle language precise: prefix-cache warmed output diverged from no-prefix-cache and first-run output under deterministic request settings.",
            ]
        )
    else:
        next_steps.extend(
            [
                "- Re-run failing or inconclusive scenarios with fewer distractors to isolate the trigger.",
                "- Add prefix-cache on/off comparison once the base trace path is stable.",
                "- If all Day 1 oracles pass, target known vLLM issues and preserve the same trace format.",
            ]
        )
    next_steps.append("")

    lines = [
        f"# Inferno {day_label} Summary",
        "",
        f"- Run ID: `{trace.run_id}`",
        f"- Created: `{trace.created_at}`",
        f"- Engine: `{trace.target.engine}`",
        f"- Model: `{trace.target.model}`",
        f"- Base URL: `{trace.target.base_url}`",
        f"- GPU: `{trace.environment.gpu_name or 'unknown'}`",
        f"- Docker image: `{trace.target.docker_image or 'unknown'}`",
        f"- Docker digest: `{trace.target.docker_image_digest or 'unknown'}`",
        f"- Requests recorded: `{len(trace.requests)}`",
        "",
        "## Oracle Results",
        "",
        "| Oracle | Status | Explanation |",
        "| --- | --- | --- |",
    ]
    for result in trace.oracle_results:
        lines.append(f"| `{result.oracle_name}` | `{result.status}` | {result.explanation} |")
    lines.extend(["", *next_steps])
    return "\n".join(lines)


def print_summary(trace: Trace) -> None:
    console = Console()
    console.print(f"[bold]Inferno trace[/bold] {trace.run_id}")
    console.print(f"target: {trace.target.engine} / {trace.target.model}")
    console.print(f"requests: {len(trace.requests)}")

    table = Table(title="Oracle Results")
    table.add_column("Oracle")
    table.add_column("Status")
    table.add_column("Explanation")
    for result in trace.oracle_results:
        style = {"pass": "green", "fail": "red", "inconclusive": "yellow"}[result.status]
        table.add_row(result.oracle_name, f"[{style}]{result.status}[/{style}]", result.explanation)
    console.print(table)
