"""Measure streamed queue, first token and aggregate throughput for concurrent agent turns."""

import argparse
import concurrent.futures
import json
import math
import re
import statistics
import threading
import time
import urllib.request


def metrics(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
        return {
            line.split()[0]: float(line.split()[1])
            for line in response.read().decode().splitlines()
            if line.startswith(
                (
                    "splash_scheduler_decode_b",
                    "splash_requests_submitted_total",
                    "splash_requests_completed_total",
                    "splash_requests_cancelled_total",
                    "splash_requests_failed_total",
                    "splash_requests_timed_out_total",
                    "splash_disk_written_bytes_total",
                    "splash_memory_pressure{",
                )
            )
        }


def request(args, lane, barrier, turn):
    prefix = (
        f"Audit module {lane} from fixture {args.tag}.\n" + "value = 1\n" * args.lines
    )
    suffix = f"\nRevision {turn}. Write a detailed Python implementation of a thread safe LRU cache with tests for key {lane}."
    messages = []
    if args.shared_lines:
        messages.append(
            dict(
                role="system",
                content=f"Source {args.tag} for review.\n"
                + "item = 0\n" * args.shared_lines,
            )
        )
    messages.append(dict(role="user", content=prefix + suffix))
    payload = dict(
        model=args.model,
        priority=args.priority,
        messages=messages,
        stream=True,
        stream_options=dict(include_usage=True),
        temperature=0,
        max_tokens=args.tokens,
    )
    if args.salt:
        payload["cache_salt"] = args.salt
    req = urllib.request.Request(
        args.url + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    barrier.wait(timeout=30)
    start = time.monotonic()
    first = usage = latency = None
    done = False
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            obj = json.loads(line[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            for choice in obj["choices"]:
                delta = choice["delta"]
                if first is None and (
                    delta.get("content") or delta.get("reasoning_content")
                ):
                    first = time.monotonic()
            if obj.get("usage"):
                usage = obj["usage"]
                latency = obj["metrics"]["request_latency"]
    if not done or first is None or not usage or not latency:
        raise RuntimeError("incomplete stream")
    return dict(
        start=start,
        end=time.monotonic(),
        ttft=1000 * (first - start),
        queue=latency["queue_to_start_ms"],
        generated=usage["completion_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        prompt=usage["prompt_tokens"],
    )


def run(args, lanes, turn):
    before = metrics(args.url)
    barrier = threading.Barrier(lanes)
    with concurrent.futures.ThreadPoolExecutor(lanes) as pool:
        rows = list(pool.map(lambda i: request(args, i, barrier, turn), range(lanes)))
    after = metrics(args.url)
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    batches = {}
    for key, value in after.items():
        match = re.fullmatch(r"splash_scheduler_decode_b([0-9]+)_total", key)
        if match and value > before[key]:
            batches[match[1]] = int(value - before[key])
    generated = sum(r["generated"] for r in rows)

    def count(snapshot, event):
        return int(snapshot[f"splash_requests_{event}_total"])

    outstanding = count(before, "submitted") - sum(
        count(before, event)
        for event in ("completed", "cancelled", "failed", "timed_out")
    )
    other = outstanding + count(after, "submitted") - count(before, "submitted") - lanes
    print(
        json.dumps(
            dict(
                lanes=lanes,
                turn=turn,
                seconds=round(elapsed, 3),
                generated=generated,
                other_requests=other,
                tok_s=round(generated / elapsed, 2),
                ttft_ms=round(statistics.median(r["ttft"] for r in rows)),
                p95_ms=round(
                    sorted(r["ttft"] for r in rows)[math.ceil(0.95 * lanes) - 1]
                ),
                queue_ms=round(statistics.median(r["queue"] for r in rows)),
                cached=sum(r["cached"] for r in rows),
                prompt=sum(r["prompt"] for r in rows),
                batches=batches,
                warning=after['splash_memory_pressure{state="warning"}'],
                written_mb=round(
                    (
                        after["splash_disk_written_bytes_total"]
                        - before["splash_disk_written_bytes_total"]
                    )
                    / 1e6
                ),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8097")
    parser.add_argument("--model", default="local/Qwen4-35B-NVFP4")
    parser.add_argument("--lanes", nargs="+", type=int, default=[1, 4, 8, 10])
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--lines", type=int, default=160)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--tag",
        default="agent",
        help="Change for a fresh prefix. Lanes are reused across widths.",
    )
    parser.add_argument(
        "--shared-lines",
        type=int,
        default=0,
        help="Common system prompt lines before each independent user prefix.",
    )
    parser.add_argument(
        "--priority", choices=["normal", "background"], default="normal"
    )
    parser.add_argument(
        "--salt", help="Fresh cache namespace without changing any prompt tokens"
    )
    args = parser.parse_args()
    if (
        min(args.lanes + [args.tokens, args.rounds]) < 1
        or min(args.lines, args.shared_lines) < 0
    ):
        parser.error(
            "positive widths, tokens and rounds and nonnegative line counts required"
        )
    for width in args.lanes:
        for turn in range(args.rounds):
            run(args, width, turn)
