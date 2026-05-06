from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class MatrixCellConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    enabled: bool = True
    engine: str
    engine_version: str | None = None
    hardware_label: str | None = None
    model: str
    oracle: str
    urls: dict[str, str] = Field(default_factory=dict)
    server: dict[str, Any] = Field(default_factory=dict)
    generation: dict[str, Any] = Field(default_factory=dict)
    prompt_family: str = "random_alnum"
    repetitions: int = 3
    logs: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)


class MatrixConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    defaults: dict[str, Any] = Field(default_factory=dict)
    cells: list[MatrixCellConfig]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_matrix_config(path: Path) -> MatrixConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defaults = raw.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError("matrix defaults must be a mapping")

    raw_cells = raw.get("cells") or []
    if not isinstance(raw_cells, list):
        raise ValueError("matrix cells must be a list")

    cells: list[MatrixCellConfig] = []
    for raw_cell in raw_cells:
        if not isinstance(raw_cell, dict):
            raise ValueError("matrix cell entries must be mappings")
        effective = _deep_merge(defaults, raw_cell)
        cells.append(MatrixCellConfig.model_validate(effective))

    return MatrixConfig(name=str(raw.get("name") or path.stem), defaults=defaults, cells=cells)
