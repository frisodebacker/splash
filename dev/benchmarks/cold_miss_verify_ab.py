#!/usr/bin/env python3
"""A/B the streamed-expert verify-row policies on an SSD-offloaded MoE model.

Starts `splash serve` for each config, sends one warm (repetitive code) and
one cold (high-entropy prose with topic switches) workload, and reads the
lifetime counters from /status before and after each workload. Reports wall
decode tok/s, average verified rows, accepted tokens per cycle and SSD GB
read per 1,000 generated tokens.

Usage:
  python3 dev/benchmarks/cold_miss_verify_ab.py --out /tmp/opencode/ab.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"

# Warm: a short, repetitive structured task whose tokens revisit the same
# experts. Cold: open-ended prose that changes subject midway, so the router
# reaches fresh experts as the answer unfolds.
WORKLOADS = {
    "warm_code": (
        "Repeat this exact Python function ten times, changing only the "
        "variable name from item to item. Do not add prose.\n\n"
        "def normalise(item):\n"
        "    value = item.strip().lower()\n"
        "    return value.replace(' ', '_')\n"
    ),
    "cold_prose": (
        "Write a flowing essay. Begin with the physics of tidal locking, "
        "then without a heading turn to the economics of sourdough bakeries, "
        "then to the history of cartography in the sixteenth century, and "
        "finish by comparing the two great migrations of the Pacific. Let "
        "each topic be fully developed before the next begins."
    ),
}

CONFIGS = {
    "all": ["--verify-rows", "all"],
    "auto": ["--verify-rows", "auto"],
    "cold_aware": ["--verify-rows", "auto", "--cold-miss-aware-verify", "on"],
}


def get_json(port: int, path: str):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        return json.load(response)


def post_chat(port: int, prompt: str, max_tokens: int, model: str):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=max(120, max_tokens * 2)) as response:
        return json.load(response)


def wait_ready(port: int, timeout: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if get_json(port, "/status").get("ready"):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(1.0)
    raise TimeoutError(f"server on port {port} did not become ready in {timeout:.0f}s")


def snapshot(status):
    metrics = status.get("metrics", {})
    experts = (status.get("streamed_experts") or {}).get("decode", {})
    return {
        "tokens": metrics.get("decode_output_tokens", 0),
        "decode_ms": metrics.get("decode_wall_ms", 0.0),
        "drafted": metrics.get("drafted_tokens", 0),
        "accepted": metrics.get("accepted_draft_tokens", 0),
        "read_bytes": experts.get("read_bytes", 0),
        "hit_rate": experts.get("hit_rate", 0.0),
    }


def measure(port: int, config: str, args) -> dict:
    wait_ready(port, args.startup_timeout)
    status = get_json(port, "/status")
    served = status.get("served_model_name") or MODEL
    report = {"config": config, "verify_rows": status.get("verify_rows"), "workloads": {}}
    for name, prompt in WORKLOADS.items():
        before = snapshot(get_json(port, "/status"))
        for _ in range(args.requests):
            reply = post_chat(port, prompt, args.max_tokens, served)
            if not reply.get("choices"):
                raise RuntimeError(f"no completion for {name}: {reply}")
        after = snapshot(get_json(port, "/status"))
        tokens = after["tokens"] - before["tokens"]
        ms = after["decode_ms"] - before["decode_ms"]
        accepted = after["accepted"] - before["accepted"]
        drafted = after["drafted"] - before["drafted"]
        cycles = max(tokens - accepted, 1)
        report["workloads"][name] = {
            "tokens": tokens,
            "tok_per_s": round(tokens / (ms / 1000.0), 3) if ms > 0 else None,
            "average_verified_rows": round(drafted / cycles + 1.0, 3),
            "accepted_per_cycle": round(accepted / cycles, 3),
            "gb_read_per_1k_tokens": round((after["read_bytes"] - before["read_bytes"]) / 1e9 / (tokens / 1000.0), 4),
            "hit_rate": after["hit_rate"],
        }
    return report


def serve(port: int, config: str, args) -> subprocess.Popen:
    command = [
        str(ROOT / "splash"),
        "serve",
        "--model",
        args.model,
        "--offline",
        "--port",
        str(port),
        "--reasoning-effort",
        "none",
        "--route-protect-top",
        str(args.protect_top),
        "--route-prior",
        str(args.route_prior),
        *CONFIGS[config],
    ]
    log = (args.out.parent / f"serve-{config}.log").open("w")
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    process._log = log  # type: ignore[attr-defined]
    return process


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    process._log.close()  # type: ignore[attr-defined]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="results JSON path")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--port", type=int, default=8596)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--requests", type=int, default=2)
    parser.add_argument("--route-prior", type=float, default=0.8)
    parser.add_argument("--protect-top", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=600)
    args = parser.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for config in args.configs:
        print(f"=== {config} ===", flush=True)
        process = serve(args.port, config, args)
        try:
            results.append(measure(args.port, config, args))
        finally:
            stop(process)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results[-1], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
