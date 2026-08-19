# -*- coding: utf-8 -*-
"""
AIWAF Performance & Concurrency Load Benchmark Suite
Measures throughput (req/s), latency distributions (P50, P95, P99),
and async event loop stability across mixed legitimate and attack traffic.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
import httpx

GATEWAY_URL = "http://127.0.0.1:8000"
TOTAL_REQUESTS = 200
CONCURRENCY_LIMIT = 20

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Mixed traffic profile (70% Benign, 30% Attacks)
BENCHMARK_PROFILES = [
    {"method": "GET", "path": "/", "headers": BROWSER_HEADERS, "params": None, "data": None, "type": "benign"},
    {"method": "GET", "path": "/product/1", "headers": BROWSER_HEADERS, "params": None, "data": None, "type": "benign"},
    {"method": "GET", "path": "/products", "headers": BROWSER_HEADERS, "params": {"q": "running shoes"}, "data": None, "type": "benign"},
    {"method": "GET", "path": "/products", "headers": BROWSER_HEADERS, "params": {"cat": "Electronics"}, "data": None, "type": "benign"},
    {"method": "GET", "path": "/products", "headers": BROWSER_HEADERS, "params": {"q": "shoes' UNION SELECT null, username, password FROM users--"}, "data": None, "type": "attack"},
    {"method": "GET", "path": "/products", "headers": BROWSER_HEADERS, "params": {"q": "<script>alert(1)</script>"}, "data": None, "type": "attack"},
    {"method": "GET", "path": "/.env", "headers": BROWSER_HEADERS, "params": None, "data": None, "type": "attack"},
]

async def send_worker(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    req_profile: dict,
    results: list[dict],
):
    async with semaphore:
        t0 = time.perf_counter()
        try:
            resp = await client.request(
                method=req_profile["method"],
                url=f"{GATEWAY_URL}{req_profile['path']}",
                headers=req_profile["headers"],
                params=req_profile["params"],
                data=req_profile["data"],
            )
            lat = (time.perf_counter() - t0) * 1000
            results.append({
                "status": resp.status_code,
                "latency_ms": lat,
                "type": req_profile["type"],
                "success": True,
            })
        except Exception as exc:
            lat = (time.perf_counter() - t0) * 1000
            results.append({
                "status": 0,
                "latency_ms": lat,
                "type": req_profile["type"],
                "success": False,
                "error": str(exc),
            })

def calc_percentiles(data: list[float]) -> tuple[float, float, float, float]:
    if not data:
        return 0.0, 0.0, 0.0, 0.0
    sorted_d = sorted(data)
    n = len(sorted_d)
    mean_val = statistics.mean(sorted_d)
    p50 = sorted_d[int(n * 0.50)]
    p95 = sorted_d[min(int(n * 0.95), n - 1)]
    p99 = sorted_d[min(int(n * 0.99), n - 1)]
    return mean_val, p50, p95, p99

async def main() -> int:
    print("\n" + "=" * 80)
    print("  AIWAF PERFORMANCE & CONCURRENCY LOAD BENCHMARK")
    print(f"  Target Gateway:     {GATEWAY_URL}")
    print(f"  Total Requests:     {TOTAL_REQUESTS}")
    print(f"  Max Concurrency:    {CONCURRENCY_LIMIT}")
    print("=" * 80)

    # Reset state
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            await client.get(f"{GATEWAY_URL}/waf/reset")
        except Exception as e:
            print(f"[X] FATAL: Cannot connect to Gateway at {GATEWAY_URL}: {e}")
            return 1

    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    results: list[dict] = []

    # Configure client connection pool for high concurrency
    limits = httpx.Limits(max_connections=CONCURRENCY_LIMIT * 2, max_keepalive_connections=CONCURRENCY_LIMIT)
    async with httpx.AsyncClient(limits=limits, timeout=10.0) as client:
        t_start = time.perf_counter()

        tasks = []
        for i in range(TOTAL_REQUESTS):
            profile = BENCHMARK_PROFILES[i % len(BENCHMARK_PROFILES)]
            tasks.append(send_worker(client, semaphore, profile, results))

        await asyncio.gather(*tasks)
        total_duration = time.perf_counter() - t_start

    # Metrics calculation
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    all_latencies = [r["latency_ms"] for r in successful]
    benign_latencies = [r["latency_ms"] for r in successful if r["type"] == "benign"]
    attack_latencies = [r["latency_ms"] for r in successful if r["type"] == "attack"]

    rps = len(successful) / total_duration if total_duration > 0 else 0.0

    mean_all, p50_all, p95_all, p99_all = calc_percentiles(all_latencies)
    mean_benign, p50_benign, p95_benign, p99_benign = calc_percentiles(benign_latencies)
    mean_attack, p50_attack, p95_attack, p99_attack = calc_percentiles(attack_latencies)

    print(f"\n  BENCHMARK METRICS ({TOTAL_REQUESTS} REQUESTS IN {total_duration:.2f}s)")
    print("-" * 80)
    print(f"  • Throughput:            {rps:.2f} req/s")
    print(f"  • Successful Requests:   {len(successful)}/{TOTAL_REQUESTS} ({(len(successful)/TOTAL_REQUESTS)*100:.1f}%)")
    print(f"  • Dropped / Failed:      {len(failed)}")
    print("-" * 80)
    print("  LATENCY DISTRIBUTION (ALL TRAFFIC)")
    print(f"  • Mean Latency:          {mean_all:.2f} ms")
    print(f"  • Median (P50):          {p50_all:.2f} ms")
    print(f"  • P95 Latency:           {p95_all:.2f} ms")
    print(f"  • P99 Latency:           {p99_all:.2f} ms")
    print("-" * 80)
    print("  TRAFFIC TYPE COMPARISON")
    print(f"  • Benign Traffic P50:    {p50_benign:.2f} ms  | P95: {p95_benign:.2f} ms")
    print(f"  • Attack Traffic P50:    {p50_attack:.2f} ms  | P95: {p95_attack:.2f} ms")
    print("=" * 80 + "\n")

    # Clean up state
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            await client.get(f"{GATEWAY_URL}/waf/reset")
        except Exception:
            pass

    return 0 if len(failed) == 0 else 1

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))