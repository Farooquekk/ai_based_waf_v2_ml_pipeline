# -*- coding: utf-8 -*-
"""
AIWAF Gateway Defense Layer Validation Suite
Tests perimeter security layers:
- Layer 1: Static / Dynamic IP Blocklist
- Layer 2 & 3: Burst Rate Limiting & Flood Detection
- Layer 4: Scanner User-Agent Signatures
- Layer 5: Suspicious Header Scoring
- Layer 6: Hidden File & Sensitive Path Extension Probing
"""

from __future__ import annotations

import sys
import time
import httpx

GATEWAY_URL = "http://127.0.0.1:8000"

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

def log_test(num: int, name: str, passed: bool, detail: str = "", lat_ms: float = 0.0):
    tag = "\033[92m[PASS]\033[0m" if passed else "\033[91m[FAIL]\033[0m"
    print(f"[{num:02d}] {tag} {name:<35} | {detail} ({lat_ms:.1f}ms)")

def run_tests() -> int:
    print("\n" + "=" * 80)
    print("  AIWAF GATEWAY DEFENSE LAYERS VALIDATION SUITE")
    print(f"  Target Gateway: {GATEWAY_URL}")
    print("=" * 80)

    # 1. Reset state
    try:
        httpx.get(f"{GATEWAY_URL}/waf/reset", timeout=3.0)
    except Exception as e:
        print(f"[X] FATAL: Cannot connect to AIWAF Gateway at {GATEWAY_URL}: {e}")
        return 1

    total_tests = 0
    passed_tests = 0
    client = httpx.Client(timeout=5.0, follow_redirects=False)

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 1: Scanner User-Agent Detection (Layer 4)
    # ─────────────────────────────────────────────────────────────────────────
    scanner_agents = [
        ("Nikto Scanner UA", "Mozilla/5.00 (Nikto/2.1.6) (Evasions:None) (Test:Port Check)"),
        ("sqlmap Injection Tool UA", "sqlmap/1.7.2#stable (https://sqlmap.org)"),
        ("Nuclei Vulnerability Tool UA", "Nuclei - Open-source project (github.com/projectdiscovery/nuclei)"),
    ]

    for label, ua in scanner_agents:
        total_tests += 1
        t0 = time.perf_counter()
        resp = client.get(f"{GATEWAY_URL}/", headers={"User-Agent": ua})
        lat = (time.perf_counter() - t0) * 1000
        
        is_blocked = resp.status_code == 403
        if is_blocked:
            passed_tests += 1
        log_test(total_tests, f"Scanner UA: {label}", is_blocked, f"Status: {resp.status_code}", lat)

    # Reset IP ban caused by scanner test
    client.get(f"{GATEWAY_URL}/waf/reset")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 2: Sensitive File Extension & Path Probing (Layer 6)
    # ─────────────────────────────────────────────────────────────────────────
    probe_paths = [
        ("Environment File Probe", "/.env"),
        ("Git Config Probe", "/.git/config"),
        ("WordPress Config Probe", "/wp-config.php"),
        ("Database Backup Probe", "/backup.sql"),
        ("Server Status Probe", "/server-status"),
    ]

    for label, path in probe_paths:
        total_tests += 1
        t0 = time.perf_counter()
        resp = client.get(f"{GATEWAY_URL}{path}", headers={"User-Agent": BROWSER_UA})
        lat = (time.perf_counter() - t0) * 1000

        is_blocked = resp.status_code == 403
        if is_blocked:
            passed_tests += 1
        log_test(total_tests, f"Probe: {label}", is_blocked, f"Path: {path} -> {resp.status_code}", lat)

    # Reset state
    client.get(f"{GATEWAY_URL}/waf/reset")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 3: Suspicious Headers & Anomalies (Layer 5)
    # ─────────────────────────────────────────────────────────────────────────
    total_tests += 1
    t0 = time.perf_counter()
    # Missing Host or suspicious accept header
    resp = client.get(f"{GATEWAY_URL}/", headers={"User-Agent": "Masscan/1.3.2"})
    lat = (time.perf_counter() - t0) * 1000
    is_blocked = resp.status_code == 403
    if is_blocked:
        passed_tests += 1
    log_test(total_tests, "Header Anomaly: Masscan Tool", is_blocked, f"Status: {resp.status_code}", lat)

    # Reset state
    client.get(f"{GATEWAY_URL}/waf/reset")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 4: Burst Rate Limiting (Layer 2 & 3)
    # ─────────────────────────────────────────────────────────────────────────
    total_tests += 1
    print("\n  [i] Testing Burst Rate Limiter (Sending rapid request burst)...")
    
    burst_blocked = False
    first_blocked_at = 0
    t0 = time.perf_counter()

    for i in range(1, 75):
        resp = client.get(f"{GATEWAY_URL}/", headers={"User-Agent": BROWSER_UA})
        if resp.status_code == 403:
            burst_blocked = True
            first_blocked_at = i
            break

    lat = (time.perf_counter() - t0) * 1000
    if burst_blocked:
        passed_tests += 1
        log_test(total_tests, "Burst Rate Limiter", True, f"Blocked at request #{first_blocked_at}", lat)
    else:
        log_test(total_tests, "Burst Rate Limiter", False, "Failed to throttle burst", lat)

    # Final Summary
    # Clear bans after test completion
    client.get(f"{GATEWAY_URL}/waf/reset")

    print("\n" + "-" * 80)
    print(f"  GATEWAY DEFENSE TESTS PASSED: {passed_tests}/{total_tests}")
    score = (passed_tests / total_tests) * 100
    print(f"  PASS RATE: {score:.2f}%")
    print("=" * 80 + "\n")

    return 0 if passed_tests == total_tests else 1

if __name__ == "__main__":
    sys.exit(run_tests())