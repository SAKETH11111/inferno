#!/usr/bin/env python3
import argparse
import json
import sys
import urllib.error
import urllib.request


PROMPT = "serving" * 48


def complete(base_url, payload):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["choices"][0]["text"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-url", default="http://127.0.0.1:8300/v1")
    parser.add_argument("--spec-url", default="http://127.0.0.1:8301/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "prompt": PROMPT,
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "max_tokens": args.max_tokens,
    }

    mismatches = 0
    first_pair = None
    for index in range(args.repetitions):
        baseline = complete(args.baseline_url, payload)
        speculative = complete(args.spec_url, payload)
        matched = baseline == speculative
        if not matched:
            mismatches += 1
            if first_pair is None:
                first_pair = (baseline, speculative)
        print(f"rep={index + 1:02d} match={matched}")

    print(f"mismatches={mismatches}/{args.repetitions}")
    if first_pair is not None:
        print(f"first_baseline={first_pair[0]!r}")
        print(f"first_spec_ngram={first_pair[1]!r}")
        print("MISMATCH REPRODUCED: ngram speculative output differs from baseline")
        return 1

    print("No mismatch reproduced")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.URLError as exc:
        print(f"request failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
