#!/usr/bin/env python3
import argparse
import json
import sys
import urllib.error
import urllib.request

PROMPT = 'yrorzlxc5y95qzsenzk5urh52zb7cq0bd1o7yq7oae5sa3gyc7vwfvj3a7bdkfim0jrol6tyqzora0byu1kyhtm98hul87vzym66l0a3u8nwl2v9afbe78r8320gtp8ggxfds2v1jkp9z8t'


def complete(base_url, model, prompt, max_tokens, seed):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pc-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--nopc-base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default='Qwen/Qwen3-0.6B')
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"prompt length: {len(PROMPT)}")
    print(f"prompt sha256: {__import__('hashlib').sha256(PROMPT.encode()).hexdigest()}")
    nopc = complete(args.nopc_base_url, args.model, PROMPT, args.max_tokens, args.seed)
    pc_cold = complete(args.pc_base_url, args.model, PROMPT, args.max_tokens, args.seed)
    pc_warm = complete(args.pc_base_url, args.model, PROMPT, args.max_tokens, args.seed)

    print(f"no prefix cache: {nopc!r}")
    print(f"prefix cache first: {pc_cold!r}")
    print(f"prefix cache warmed: {pc_warm!r}")

    if pc_warm != nopc:
        print("BUG REPRODUCED: warmed prefix-cache output differs from no-prefix-cache output")
        return 1
    print("No mismatch reproduced")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as exc:
        print(f"request failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
