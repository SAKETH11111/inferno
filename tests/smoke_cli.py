from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(port: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError("fake server did not start")


def run(args: list[str]) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    port = free_port()
    pc_port = free_port()
    nopc_port = free_port()
    spec_port = free_port()
    structured_valid_port = free_port()
    structured_invalid_port = free_port()
    batch_mismatch_port = free_port()
    trace_path = ROOT / "runs" / "smoke_trace.json"
    summary_path = ROOT / "runs" / "smoke_summary.md"
    day2_trace_path = ROOT / "runs" / "smoke_day2_trace.json"
    day2_summary_path = ROOT / "runs" / "smoke_day2_summary.md"
    day3_trace_path = ROOT / "runs" / "smoke_day3_trace.json"
    day3_bundle_path = ROOT / "repros" / "smoke-day3"
    matrix_config_path = ROOT / "runs" / "smoke_matrix.yaml"
    matrix_run_dir = ROOT / "runs" / "smoke_matrix_run"
    matrix_report_path = ROOT / "runs" / "smoke_matrix_report.md"
    matrix_candidates_path = ROOT / "runs" / "smoke_finding_candidates.md"
    spec_trace_bundle = ROOT / "runs" / "smoke_spec_trace_bundle"
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "tests" / "fake_openai_server.py"), "--port", str(port)],
        cwd=ROOT,
    )
    pc_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(pc_port),
            "--mode",
            "pc",
        ],
        cwd=ROOT,
    )
    nopc_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(nopc_port),
            "--mode",
            "nopc",
        ],
        cwd=ROOT,
    )
    spec_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(spec_port),
            "--mode",
            "spec_mismatch",
        ],
        cwd=ROOT,
    )
    structured_valid_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(structured_valid_port),
            "--mode",
            "structured_valid",
        ],
        cwd=ROOT,
    )
    structured_invalid_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(structured_invalid_port),
            "--mode",
            "structured_invalid",
        ],
        cwd=ROOT,
    )
    batch_mismatch_server = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "tests" / "fake_openai_server.py"),
            "--port",
            str(batch_mismatch_port),
            "--mode",
            "batch_mismatch",
        ],
        cwd=ROOT,
    )
    try:
        wait_for_server(port)
        wait_for_server(pc_port)
        wait_for_server(nopc_port)
        wait_for_server(spec_port)
        wait_for_server(structured_valid_port)
        wait_for_server(structured_invalid_port)
        wait_for_server(batch_mismatch_port)
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "run",
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "fake-model",
                "--out",
                str(trace_path),
                "--burst-trials",
                "2",
                "--timeout-s",
                "10",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "summarize",
                str(trace_path),
                "--out",
                str(summary_path),
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "day2",
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--nopc-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--batch-base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "fake-model",
                "--out",
                str(day2_trace_path),
                "--issue25194-runs",
                "2",
                "--burst-trials",
                "2",
                "--timeout-s",
                "10",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "summarize",
                str(day2_trace_path),
                "--out",
                str(day2_summary_path),
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "day3",
                "--source",
                str(day2_trace_path),
                "--prompt-index",
                "1",
                "--out",
                str(day3_trace_path),
                "--bundle",
                str(day3_bundle_path),
                "--base-url",
                f"http://127.0.0.1:{pc_port}/v1",
                "--nopc-base-url",
                f"http://127.0.0.1:{nopc_port}/v1",
                "--timeout-s",
                "10",
                "--confirmation-trials",
                "3",
            ]
        )
        matrix_config_path.write_text(
            f"""
name: sprint2_smoke
defaults:
  engine: fake
  engine_version: smoke
  hardware_label: local-smoke
  model: fake-model
  generation:
    temperature: 0
    top_p: 1
    seed: 42
    max_tokens: 4
  repetitions: 2
cells:
  - id: smoke_prefix_cache_fail
    oracle: prefix_cache
    repetitions: 1
    prompt_family: random_alnum
    urls:
      pc: http://127.0.0.1:{pc_port}/v1
      nopc: http://127.0.0.1:{nopc_port}/v1
  - id: smoke_streaming_pass
    oracle: streaming_vs_nonstreaming
    prompt_family: code_like
    parameters:
      prompt_count: 2
    generation:
      max_tokens: 12
    urls:
      base: http://127.0.0.1:{port}/v1
  - id: smoke_speculative_pass
    oracle: speculative_lossless
    prompt_family: repeated_pattern
    parameters:
      prompt_count: 3
    urls:
      baseline: http://127.0.0.1:{port}/v1
      spec: http://127.0.0.1:{port}/v1
  - id: smoke_speculative_fail
    oracle: speculative_lossless
    prompt_family: repeated_pattern
    parameters:
      prompt_count: 3
    urls:
      baseline: http://127.0.0.1:{port}/v1
      spec: http://127.0.0.1:{spec_port}/v1
  - id: smoke_structured_valid
    oracle: structured_output
    prompt_family: json_like
    parameters:
      endpoint: chat_completions
      prompt_count: 2
      modes:
        - solo_nonstream
        - stream_nonstream
    generation:
      max_tokens: 64
    urls:
      structured: http://127.0.0.1:{structured_valid_port}/v1
  - id: smoke_structured_invalid
    oracle: structured_output
    prompt_family: json_like
    parameters:
      endpoint: chat_completions
      prompt_count: 2
      modes:
        - solo_nonstream
    generation:
      max_tokens: 64
    urls:
      structured: http://127.0.0.1:{structured_invalid_port}/v1
  - id: smoke_batch_mismatch
    oracle: batch_invariance
    prompt_family: random_alnum
    parameters:
      prompt_params:
        length: 48
      batch_sizes: [4]
      orderings: [target_first, target_last]
      stagger_s: 0.001
      distractor_length: 32
    generation:
      max_tokens: 8
    urls:
      batch_invariant: http://127.0.0.1:{batch_mismatch_port}/v1
  - id: smoke_disabled_cell
    enabled: false
    oracle: prefix_cache
    prompt_family: random_alnum
    urls:
      pc: http://127.0.0.1:{pc_port}/v1
      nopc: http://127.0.0.1:{nopc_port}/v1
  - id: smoke_missing_url_setup_failed
    oracle: prefix_cache
    prompt_family: random_alnum
    urls:
      pc: http://127.0.0.1:{pc_port}/v1
""".strip()
            + "\n",
            encoding="utf-8",
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "matrix",
                "run",
                str(matrix_config_path),
                "--out",
                str(matrix_run_dir),
                "--timeout-s",
                "10",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "matrix",
                "summarize",
                str(matrix_run_dir),
                "--out",
                str(matrix_report_path),
                "--candidates-out",
                str(matrix_candidates_path),
            ]
        )
        (spec_trace_bundle / "evidence").mkdir(parents=True, exist_ok=True)
        (spec_trace_bundle / "server_logs").mkdir(parents=True, exist_ok=True)
        (spec_trace_bundle / "README.md").write_text("# Smoke speculative bundle\n", encoding="utf-8")
        (spec_trace_bundle / "model_snapshot.json").write_text(
            '{"model_id":"fake-model","revision":"smoke"}\n',
            encoding="utf-8",
        )
        (spec_trace_bundle / "server_logs" / "vllm_ngram.log").write_text(
            "INFO SpecDecoding metrics: Mean acceptance length: 1.00, "
            "Accepted throughput: 0.00 tokens/s, Drafted throughput: 1.00 tokens/s, "
            "Accepted: 0 tokens, Drafted: 4 tokens, Per-position acceptance rate: "
            "0.000, 0.000, 0.000, 0.000, Avg Draft acceptance rate: 0.0%\n",
            encoding="utf-8",
        )
        (spec_trace_bundle / "evidence" / "serving_responses.jsonl").write_text(
            "\n".join(
                [
                    '{"id":"rep01_baseline","role":"baseline","output_text":"abc provided",'
                    '"raw_json":{"choices":[{"token_ids":null}]}}',
                    '{"id":"rep01_spec_ngram","role":"spec_ngram","output_text":"abc has",'
                    '"raw_json":{"choices":[{"token_ids":null}]}}',
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        run(
            [
                sys.executable,
                "-m",
                "inferno",
                "spec-trace",
                "--bundle",
                str(spec_trace_bundle),
                "--tokenizer-model",
                str(spec_trace_bundle / "missing-tokenizer"),
            ]
        )
    finally:
        for process in (
            server,
            pc_server,
            nopc_server,
            spec_server,
            structured_valid_server,
            structured_invalid_server,
            batch_mismatch_server,
        ):
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    main()
