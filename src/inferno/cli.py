from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .day2 import run_day2_trace
from .day3 import run_day3
from .matrix_runner import run_matrix_sync, summarize_matrix
from .runner import run_trace
from .spec_trace import build_spec_trace_bundle
from .summarize import load_trace, print_summary, render_markdown

app = typer.Typer(no_args_is_help=True)
matrix_app = typer.Typer(no_args_is_help=True)
app.add_typer(matrix_app, name="matrix")
console = Console()


@app.command()
def run(
    base_url: Annotated[str, typer.Option(help="OpenAI-compatible base URL ending in /v1.")] = "http://127.0.0.1:8000/v1",
    model: Annotated[str, typer.Option(help="Model name to send in completion payloads.")] = "Qwen/Qwen3-0.6B",
    out: Annotated[Path, typer.Option(help="Trace JSON output path.")] = Path("runs/day1_trace.json"),
    engine: Annotated[str, typer.Option(help="Inference engine label for trace metadata.")] = "vllm",
    docker_image: Annotated[str | None, typer.Option(help="Docker image to inspect and record.")] = None,
    server_command: Annotated[str | None, typer.Option(help="Server launch command to record in the trace.")] = None,
    seed: Annotated[int, typer.Option(help="Seed passed in completion payloads.")] = 42,
    timeout_s: Annotated[float, typer.Option(help="Per-request timeout in seconds.")] = 120,
    burst_trials: Annotated[int, typer.Option(help="Number of solo-vs-burst trials.")] = 20,
    burst_size: Annotated[int, typer.Option(help="Number of distractor requests per burst.")] = 7,
    stagger_s: Annotated[float, typer.Option(help="Delay between burst request starts.")] = 0.05,
    skip_health: Annotated[bool, typer.Option(help="Skip GET /models health check.")] = False,
) -> None:
    """Run Day 1 deterministic repeatability and solo-vs-burst scenarios."""
    trace = asyncio.run(
        run_trace(
            base_url=base_url,
            model=model,
            out=out,
            engine=engine,
            docker_image=docker_image,
            server_command=server_command,
            seed=seed,
            timeout_s=timeout_s,
            burst_trials=burst_trials,
            burst_size=burst_size,
            stagger_s=stagger_s,
            skip_health=skip_health,
        )
    )
    console.print(f"[green]wrote trace[/green] {out}")
    print_summary(trace)


@app.command()
def day2(
    base_url: Annotated[str, typer.Option(help="Prefix-cache-enabled OpenAI-compatible base URL ending in /v1.")] = "http://127.0.0.1:8000/v1",
    model: Annotated[str, typer.Option(help="Model name to send in completion payloads.")] = "Qwen/Qwen3-0.6B",
    out: Annotated[Path, typer.Option(help="Trace JSON output path.")] = Path("runs/day2_trace.json"),
    nopc_base_url: Annotated[str | None, typer.Option(help="No-prefix-cache base URL ending in /v1.")] = None,
    batch_base_url: Annotated[str | None, typer.Option(help="Batch-invariant-mode base URL ending in /v1.")] = None,
    engine: Annotated[str, typer.Option(help="Inference engine label for trace metadata.")] = "vllm",
    docker_image: Annotated[str | None, typer.Option(help="Docker image to inspect and record.")] = None,
    seed: Annotated[int, typer.Option(help="Seed passed in completion payloads.")] = 42,
    timeout_s: Annotated[float, typer.Option(help="Per-request timeout in seconds.")] = 120,
    issue25194_runs: Annotated[int, typer.Option(help="Repeated long-prompt runs for the #25194 probe.")] = 20,
    burst_trials: Annotated[int, typer.Option(help="Number of batch-invariant solo-vs-burst trials.")] = 10,
    burst_size: Annotated[int, typer.Option(help="Number of distractor requests per batch-invariant burst.")] = 7,
    stagger_s: Annotated[float, typer.Option(help="Delay between burst request starts.")] = 0.05,
    skip_health: Annotated[bool, typer.Option(help="Skip GET /models health checks.")] = False,
) -> None:
    """Run Day 2 prefix-cache, streaming, batch-invariance, and known-issue probes."""
    trace = asyncio.run(
        run_day2_trace(
            base_url=base_url,
            model=model,
            out=out,
            nopc_base_url=nopc_base_url,
            batch_base_url=batch_base_url,
            engine=engine,
            docker_image=docker_image,
            seed=seed,
            timeout_s=timeout_s,
            issue25194_runs=issue25194_runs,
            burst_trials=burst_trials,
            burst_size=burst_size,
            stagger_s=stagger_s,
            skip_health=skip_health,
        )
    )
    console.print(f"[green]wrote trace[/green] {out}")
    print_summary(trace)


@app.command()
def day3(
    source: Annotated[Path, typer.Option(help="Source Day 2 trace JSON path.")] = Path("runs/day2_trace.json"),
    prompt_index: Annotated[int, typer.Option(help="Day 2 prefix prompt index to reduce.")] = 1,
    out: Annotated[Path, typer.Option(help="Minimized Day 3 trace JSON output path.")] = Path("runs/day3_trace.json"),
    bundle: Annotated[Path, typer.Option(help="Repro bundle output directory.")] = Path("repros/prefix-cache-qwen3-0.6b"),
    base_url: Annotated[str, typer.Option(help="Prefix-cache-enabled OpenAI-compatible base URL ending in /v1.")] = "http://127.0.0.1:8000/v1",
    nopc_base_url: Annotated[str, typer.Option(help="No-prefix-cache base URL ending in /v1.")] = "http://127.0.0.1:8001/v1",
    model: Annotated[str | None, typer.Option(help="Override model name. Defaults to source trace model.")] = None,
    docker_image: Annotated[str | None, typer.Option(help="Docker image to inspect and record.")] = "vllm/vllm-openai:latest",
    timeout_s: Annotated[float, typer.Option(help="Per-request timeout in seconds.")] = 120,
    confirmation_trials: Annotated[int, typer.Option(help="Final confirmation trial count.")] = 3,
    pc_log: Annotated[Path | None, typer.Option(help="Optional prefix-cache server log path to copy into bundle.")] = None,
    nopc_log: Annotated[Path | None, typer.Option(help="Optional no-prefix-cache server log path to copy into bundle.")] = None,
    skip_health: Annotated[bool, typer.Option(help="Skip GET /models health checks.")] = False,
) -> None:
    """Reduce the Day 2 prefix-cache failure and export a maintainer-ready repro bundle."""
    trace = asyncio.run(
        run_day3(
            source=source,
            prompt_index=prompt_index,
            out=out,
            bundle=bundle,
            pc_base_url=base_url,
            nopc_base_url=nopc_base_url,
            model=model,
            docker_image=docker_image,
            timeout_s=timeout_s,
            confirmation_trials=confirmation_trials,
            pc_log=pc_log,
            nopc_log=nopc_log,
            skip_health=skip_health,
        )
    )
    console.print(f"[green]wrote trace[/green] {out}")
    console.print(f"[green]wrote bundle[/green] {bundle}")
    print_summary(trace)


@app.command()
def summarize(
    trace_path: Annotated[Path, typer.Argument(help="Trace JSON path.")],
    out: Annotated[Path | None, typer.Option(help="Optional Markdown summary output path.")] = None,
) -> None:
    """Print and optionally write a Markdown summary for a trace."""
    trace = load_trace(trace_path)
    print_summary(trace)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(trace), encoding="utf-8")
        console.print(f"[green]wrote summary[/green] {out}")


@app.command("spec-trace")
def spec_trace(
    bundle: Annotated[Path, typer.Option(help="Speculative-decoding repro bundle directory.")] = Path(
        "repros/vllm-spec-ngram-qwen3-0.6b-a100"
    ),
    out: Annotated[Path | None, typer.Option(help="Optional spec_step_trace.json output path.")] = None,
    tokenizer_model: Annotated[str | None, typer.Option(help="Tokenizer model id for output retokenization.")] = None,
    tokenizer_revision: Annotated[str | None, typer.Option(help="Tokenizer revision for output retokenization.")] = None,
    fallback_byte_tokenizer: Annotated[
        bool, typer.Option(help="Fall back to UTF-8 byte tokenization if the HF tokenizer cannot load.")
    ] = True,
) -> None:
    """Enrich a speculative-decoding repro bundle with token and step-trace evidence."""
    trace = build_spec_trace_bundle(
        bundle=bundle,
        out=out,
        tokenizer_model=tokenizer_model,
        tokenizer_revision=tokenizer_revision,
        fallback_byte_tokenizer=fallback_byte_tokenizer,
    )
    output_path = out or (bundle / "spec_step_trace.json")
    summary = trace["summary"]
    first = summary.get("representative_first_token_divergence") or {}
    console.print(f"[green]wrote spec trace[/green] {output_path}")
    console.print(f"pairs={summary['pairs']} mismatches={summary['mismatches']}")
    console.print(f"first_byte_divergence_values={summary['first_byte_divergence_values']}")
    console.print(f"first_token_divergence_values={summary['first_token_divergence_values']}")
    console.print(
        "representative_token_divergence="
        f"baseline {first.get('baseline_token_text')!r} -> ngram {first.get('spec_ngram_token_text')!r}"
    )
    console.print(
        "scheduled_spec_decode_tokens_question="
        f"{trace['scheduled_spec_decode_tokens_question']['answer']}"
    )


@matrix_app.command("run")
def matrix_run(
    config: Annotated[Path, typer.Argument(help="Matrix config YAML path.")] = Path("experiments/sprint2.yaml"),
    out: Annotated[Path, typer.Option(help="Matrix run output directory.")] = Path("runs/sprint2"),
    only_local: Annotated[bool, typer.Option(help="Skip cells with non-local URLs.")] = False,
    skip_disabled: Annotated[bool, typer.Option(help="Skip disabled cells instead of writing setup-failed cells.")] = False,
    timeout_s: Annotated[float, typer.Option(help="Per-request timeout in seconds.")] = 120,
) -> None:
    """Run a matrix of differential serving oracles from YAML config."""
    outputs = run_matrix_sync(
        config_path=config,
        out=out,
        only_local=only_local,
        skip_disabled=skip_disabled,
        timeout_s=timeout_s,
    )
    console.print(f"[green]wrote matrix cells[/green] {len(outputs)} under {out}")


@matrix_app.command("summarize")
def matrix_summarize(
    run_dir: Annotated[Path, typer.Argument(help="Matrix run directory with per-cell outputs.")],
    out: Annotated[Path, typer.Option(help="Markdown matrix report output path.")] = Path("reports/sprint2_matrix.md"),
    candidates_out: Annotated[Path | None, typer.Option(help="Optional finding candidates report output path.")] = Path(
        "reports/finding_candidates.md"
    ),
) -> None:
    """Summarize matrix cell results into pass/fail/flaky/setup-failed tables."""
    matrix_path, candidates_path = summarize_matrix(run_dir=run_dir, out=out, candidates_out=candidates_out)
    console.print(f"[green]wrote matrix summary[/green] {matrix_path}")
    if candidates_path is not None:
        console.print(f"[green]wrote finding candidates[/green] {candidates_path}")
