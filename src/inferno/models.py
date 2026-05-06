from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TargetInfo(BaseModel):
    engine: str = "vllm"
    model: str
    base_url: str
    server_command: str | None = None
    docker_image: str | None = None
    docker_image_digest: str | None = None
    engine_version: str | None = None
    model_revision: str | None = None
    server_flags: dict[str, Any] = Field(default_factory=dict)


class EnvironmentInfo(BaseModel):
    host_os: str
    platform: str
    python_version: str
    gpu_name: str | None = None
    gpu_uuid: str | None = None
    nvidia_smi: str | None = None
    nvidia_smi_q: str | None = None
    cuda_version: str | None = None
    driver_version: str | None = None
    docker_info: str | None = None
    engine_collect_env: str | None = None


class ManifestInfo(BaseModel):
    inferno_git_sha: str | None = None
    hardware_label: str | None = None
    engine_version: str | None = None
    docker_image: str | None = None
    docker_image_digest: str | None = None
    server_command: str | None = None
    server_flags: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None
    model_revision: str | None = None
    model_config_sha256: str | None = None
    tokenizer_config_sha256: str | None = None
    tokenizer_json_sha256: str | None = None
    logs: list[str] = Field(default_factory=list)
    environment_snapshot: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScenarioInfo(BaseModel):
    oracle_name: str
    parameters: dict[str, Any]
    trial_count: int


class RequestRecord(BaseModel):
    request_id: str
    scenario: str
    role: str
    prompt: str
    payload: dict[str, Any]
    start_time: str
    end_time: str | None = None


class ResponseRecord(BaseModel):
    request_id: str
    http_status: int | None = None
    latency_ms: float
    raw_json: dict[str, Any] | None = None
    output_text: str | None = None
    error: str | None = None
    timed_out: bool = False


class OracleResult(BaseModel):
    oracle_name: str
    status: Literal["pass", "fail", "inconclusive"]
    compared_request_ids: list[str] = Field(default_factory=list)
    explanation: str


class Trace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "inferno.day1.v1"
    run_id: str
    created_at: str
    target: TargetInfo
    environment: EnvironmentInfo
    scenario: ScenarioInfo
    requests: list[RequestRecord]
    responses: list[ResponseRecord]
    oracle_results: list[OracleResult]
    manifest: ManifestInfo | None = None
