"""Measure server-reported stage latencies at a fixed concurrency level."""

import argparse
import asyncio
import json
import platform
import subprocess
from pathlib import Path
from statistics import quantiles
from time import perf_counter

import httpx

from app.config import Settings


def hardware():
    def info(command):
        try:
            return subprocess.check_output(
                command, text=True, timeout=4, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    if platform.system() == "Darwin":
        cpu = info(["sysctl", "-n", "machdep.cpu.brand_string"])
        ram = info(["sysctl", "-n", "hw.memsize"])
    else:
        cpu = platform.processor() or platform.machine()
        ram = (
            Path("/proc/meminfo").read_text().splitlines()[0]
            if Path("/proc/meminfo").exists()
            else None
        )
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "ram": ram,
        "docker_cpu_and_memory_bytes": info(
            ["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"]
        ),
    }


def distribution(values):
    cuts = quantiles(values, n=100, method="inclusive")
    return {"p50_ms": cuts[49], "p95_ms": cuts[94], "p99_ms": cuts[98]}


async def run(client, claims, endpoint, mode, n, concurrency, *, cold=False):
    async def call(i):
        body = {"claim": claims[i % len(claims)], "mode": mode, "top_k": 5}
        if endpoint == "verify":
            body["bypass_cache"] = cold
        response = await client.post("/v1/" + endpoint, json=body)
        response.raise_for_status()
        data = response.json()
        if endpoint == "verify":
            if data["metadata"]["cache_hit"] == cold:
                raise RuntimeError("Unexpected cache state during benchmark")
            if data["status"] != "ok":
                raise RuntimeError("Verification failed during benchmark")
            stages = data["metadata"]["latency_ms"]
            return stages if cold else {"cache_hit_ms": stages["total_ms"]}
        return {k: data[k] for k in ("retrieval_ms", "rerank_ms")}

    work = iter(range(n))

    async def worker():
        return [await call(i) for i in work]

    start = perf_counter()
    rows = [
        row
        for group in await asyncio.gather(*(worker() for _ in range(concurrency)))
        for row in group
    ]
    duration = perf_counter() - start
    return {
        "endpoint": endpoint,
        "mode": mode,
        "requests": n,
        "concurrency": concurrency,
        "rps": n / duration,
        "duration_sec": duration,
        "stages": {key: distribution([row[key] for row in rows]) for key in rows[0]},
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", default=Settings().default_retrieval_mode)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--working-set", type=int, default=300, help="Cycle through the first N claims"
    )
    verification = parser.add_mutually_exclusive_group()
    verification.add_argument(
        "--cold-verify",
        action="store_true",
        help="Call verification with cache reads and writes disabled",
    )
    verification.add_argument(
        "--cached-verify", action="store_true", help="Require previously cached claims"
    )
    parser.add_argument(
        "--prime",
        action="store_true",
        help="Warm the verification cache before starting the timer",
    )
    args = parser.parse_args()
    if args.prime and not args.cached_verify:
        parser.error("--prime requires --cached-verify")
    if args.requests < 2 or args.concurrency < 1 or not 1 <= args.working_set <= 300:
        parser.error(
            "Use at least two requests, one worker and a working set of 1 to 300 claims"
        )
    claims = [
        json.loads(line)["claim"]
        for line in (Settings().data_dir / "claims_dev.jsonl").read_text().splitlines()
    ]
    claims = claims[: args.working_set]
    async with httpx.AsyncClient(base_url=args.base_url, timeout=120) as client:
        endpoint = "verify" if args.cached_verify or args.cold_verify else "retrieve"
        if args.prime:
            for claim in claims:
                response = await client.post(
                    "/v1/verify", json={"claim": claim, "mode": args.mode, "top_k": 5}
                )
                response.raise_for_status()
                if response.json()["status"] != "ok":
                    raise RuntimeError("Cache warm-up requires successful verification")
        results = await run(
            client,
            claims,
            endpoint,
            args.mode,
            args.requests,
            args.concurrency,
            cold=args.cold_verify,
        )
    print(json.dumps({**hardware(), **results}))


if __name__ == "__main__":
    asyncio.run(main())
