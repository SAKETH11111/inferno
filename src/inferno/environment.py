from __future__ import annotations

import platform
import re
import subprocess
import sys
import hashlib
import json
from pathlib import Path
from typing import Any

from .models import EnvironmentInfo


def _run(args: list[str], *, timeout: float = 10) -> str | None:
    try:
        completed = subprocess.run(args, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _run_docker(args: list[str], *, timeout: float = 20) -> str | None:
    output = _run(["docker", *args], timeout=timeout)
    if output is not None:
        return output
    return _run(["sudo", "-n", "docker", *args], timeout=timeout)


def docker_digest(image: str | None) -> str | None:
    if not image:
        return None
    output = _run_docker(["image", "inspect", image, "--format", "{{index .RepoDigests 0}}"])
    if not output or output.startswith("<no value>"):
        return None
    return output


def docker_inspect(image: str | None) -> str | None:
    if not image:
        return None
    output = _run_docker(["image", "inspect", image], timeout=20)
    if not output:
        return None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return output
    return json.dumps(parsed, indent=2)


def git_sha(cwd: Path | None = None) -> str | None:
    location = str(cwd) if cwd is not None else None
    output = _run(["git", "-C", location, "rev-parse", "HEAD"] if location else ["git", "rev-parse", "HEAD"])
    if output:
        return output
    if cwd is not None:
        return None
    # Fall back to current working directory if no explicit path was supplied.
    return _run(["git", "rev-parse", "HEAD"])


def sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def hf_cached_file_hashes(model_id: str, revision: str | None = None) -> dict[str, Any]:
    """Hash key Hugging Face model files if they are already available locally."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        return {"available": False, "error": "huggingface_hub is not installed"}

    files = ["config.json", "tokenizer_config.json", "tokenizer.json"]
    result: dict[str, Any] = {"available": True, "model_id": model_id, "revision": revision, "files": {}}
    for filename in files:
        try:
            cached = try_to_load_from_cache(model_id, filename, revision=revision)
        except (EntryNotFoundError, OSError, ValueError) as exc:
            result["files"][filename] = {"path": None, "sha256": None, "error": str(exc)}
            continue
        if not cached or not isinstance(cached, str):
            result["files"][filename] = {"path": None, "sha256": None}
            continue
        path = Path(cached)
        result["files"][filename] = {"path": str(path), "sha256": sha256_file(path)}
    return result


def collect_environment() -> EnvironmentInfo:
    nvidia_smi = _run(["nvidia-smi"])
    nvidia_smi_q = _run(["nvidia-smi", "-q"], timeout=20)
    docker_info = _run_docker(["info"], timeout=20)
    engine_collect_env = (
        _run([sys.executable, "-m", "vllm.collect_env"], timeout=30)
        or _run(["python3", "-m", "vllm.collect_env"], timeout=30)
    )
    gpu_name = None
    gpu_uuid = None
    cuda_version = None
    driver_version = None

    if nvidia_smi:
        gpu_query = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader",
            ]
        )
        if gpu_query:
            first_line = gpu_query.splitlines()[0]
            pieces = [piece.strip() for piece in first_line.split(",")]
            gpu_name = pieces[0] if pieces else None
            gpu_uuid = pieces[1] if len(pieces) > 1 else None
            driver_version = pieces[2] if len(pieces) > 2 else None

        cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", nvidia_smi)
        if cuda_match:
            cuda_version = cuda_match.group(1)

    return EnvironmentInfo(
        host_os=platform.system(),
        platform=platform.platform(),
        python_version=sys.version.split()[0],
        gpu_name=gpu_name,
        gpu_uuid=gpu_uuid,
        nvidia_smi=nvidia_smi,
        nvidia_smi_q=nvidia_smi_q,
        cuda_version=cuda_version,
        driver_version=driver_version,
        docker_info=docker_info,
        engine_collect_env=engine_collect_env,
    )
