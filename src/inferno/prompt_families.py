from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Any


DEFAULT_BOUNDARIES = [15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256]


@dataclass
class PromptFamilyResult:
    prompts: list[str]
    note: str | None = None


def _random_alnum(rng: random.Random, length: int) -> str:
    alphabet = string.ascii_lowercase + string.ascii_uppercase + string.digits
    return "".join(rng.choices(alphabet, k=length))


def _bounded_lengths(parameters: dict[str, Any], count: int) -> list[int]:
    boundaries = parameters.get("boundaries") or DEFAULT_BOUNDARIES
    if not isinstance(boundaries, list) or not boundaries:
        boundaries = DEFAULT_BOUNDARIES
    lengths = []
    for i in range(count):
        base = int(boundaries[i % len(boundaries)])
        lengths.append(max(1, base))
    return lengths


def _tokenizer_for(params: dict[str, Any]) -> tuple[Any | None, str | None]:
    model = params.get("tokenizer_model") or params.get("model")
    if not isinstance(model, str) or not model:
        return None, "token_boundary needs `model` or `tokenizer_model` to load a tokenizer."
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, "token_boundary could not import transformers."

    local_only = bool(params.get("tokenizer_local_files_only", True))
    try:
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
    except Exception as exc:  # noqa: BLE001 - this is a best-effort prompt generator.
        mode = "local cache" if local_only else "Hugging Face"
        return None, f"token_boundary could not load tokenizer for {model} from {mode}: {exc}"
    return tokenizer, None


def _token_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _token_boundary_prompts(rng: random.Random, params: dict[str, Any], count: int) -> PromptFamilyResult:
    tokenizer, error = _tokenizer_for(params)
    target_lengths = _bounded_lengths(params, count)
    if tokenizer is None:
        fallback = [_random_alnum(rng, int(length)) for length in target_lengths]
        return PromptFamilyResult(
            prompts=fallback,
            note=f"{error} Fell back to character-sized boundary prompts; do not treat this as token-boundary evidence.",
        )

    prefix = str(params.get("prefix", "Inferno token boundary probe:"))
    pieces = [
        " cache",
        " boundary",
        " prefix",
        " deterministic",
        " serving",
        " 7777",
        " kv",
        " page",
        " block",
    ]
    prompts: list[str] = []
    actual_lengths: list[int] = []
    for target in target_lengths:
        prompt = prefix
        guard = 0
        while _token_len(tokenizer, prompt) < target and guard < target * 8 + 128:
            prompt += rng.choice(pieces)
            guard += 1
        prompts.append(prompt)
        actual_lengths.append(_token_len(tokenizer, prompt))
    return PromptFamilyResult(
        prompts=prompts,
        note="token_boundary used model tokenizer; target token lengths "
        + ",".join(str(item) for item in target_lengths)
        + " actual "
        + ",".join(str(item) for item in actual_lengths),
    )


def generate_prompts(
    family: str,
    *,
    count: int,
    seed: int = 42,
    parameters: dict[str, Any] | None = None,
) -> PromptFamilyResult:
    params = parameters or {}
    rng = random.Random(seed)
    requested = max(1, count)

    if family == "random_alnum":
        length = int(params.get("length", 256))
        return PromptFamilyResult(prompts=[_random_alnum(rng, length) for _ in range(requested)])

    if family == "token_boundary":
        return _token_boundary_prompts(rng, params, requested)

    if family == "shared_prefix":
        prefix_length = int(params.get("prefix_length", 96))
        suffix_length = int(params.get("suffix_length", 64))
        prefix = _random_alnum(rng, prefix_length)
        prompts = [prefix + _random_alnum(rng, suffix_length) for _ in range(requested)]
        return PromptFamilyResult(prompts=prompts)

    if family == "repeated_pattern":
        patterns = ["abc123", "serving", "kvcache", "inferno", "json_key"]
        prompts = []
        for i in range(requested):
            pattern = patterns[i % len(patterns)]
            repeats = int(params.get("repeats", 40 + (i % 10)))
            prompts.append((pattern * repeats)[: int(params.get("max_chars", 512))])
        return PromptFamilyResult(prompts=prompts)

    if family == "unicode_whitespace":
        chars = [" ", "\t", "\n", "\u00A0", "\u2009", "\u200B"]
        prompts = []
        for i in range(requested):
            lead = "prefix-cache-boundary"
            middle = "".join(rng.choice(chars) for _ in range(48 + (i % 16)))
            tail = _random_alnum(rng, 64)
            prompts.append(f"{lead}{middle}{tail}")
        return PromptFamilyResult(prompts=prompts)

    if family == "code_like":
        prompts = []
        for i in range(requested):
            fn = f"compute_{i}"
            val = _random_alnum(rng, 24)
            prompts.append(
                "def "
                + fn
                + "(x):\n"
                + f"    cache_key = '{val}'\n"
                + "    return x * 2\n"
                + "# explain deterministic serving behavior"
            )
        return PromptFamilyResult(prompts=prompts)

    if family == "json_like":
        prompts = []
        for i in range(requested):
            token = _random_alnum(rng, 12)
            prompts.append(
                "{"
                + f"\"id\":\"REQ-{i:04d}\",\"token\":\"{token}\",\"mode\":\"deterministic\","
                + "\"notes\":[\"prefix\",\"cache\",\"warm\"]}"
            )
        return PromptFamilyResult(prompts=prompts)

    if family == "llm_generated_stress":
        # Sprint 2 ships this as an explicit stub. We do not silently pretend to call an LLM.
        note = "llm_generated_stress used documented fallback prompts; live LLM synthesis is not implemented."
        fallback = generate_prompts("shared_prefix", count=requested, seed=seed + 17, parameters=params)
        return PromptFamilyResult(prompts=fallback.prompts, note=note)

    raise ValueError(f"unsupported prompt family: {family}")
