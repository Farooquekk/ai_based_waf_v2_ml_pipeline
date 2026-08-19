# -*- coding: utf-8 -*-
"""
AIWAF Master End-to-End Security & Compliance Audit Runner
Orchestrates test suites 01 to 04 and outputs a unified audit summary report.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SUITES = [
    ("Exploit Detection Suite", BASE_DIR / "01_exploit_detection" / "01_test_attack_vectors.py"),
    ("False Positive Validation Suite", BASE_DIR / "02_false_positive_validation" / "01_test_benign_traffic.py"),
    ("Gateway Defense Mechanisms Suite", BASE_DIR / "03_gateway_defense_layers" / "01_test_waf_mechanisms.py"),
    ("Performance & Concurrency Load Suite", BASE_DIR / "04_performance_load" / "01_benchmark_latency_load.py"),
]

def main() -> int:
    print("\n" + "#" * 80)
    print("  AIWAF MASTER END-TO-END AUDIT SUITE EXECUTION")
    print(f"  Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print("#" * 80 + "\n")

    results = []
    t_global_start = time.perf_counter()

    for name, script_path in SUITES:
        print(f"\n>>> Running: {name}")
        print(f"    Path: {script_path}")
        print("-" * 80)

        if not script_path.exists():
            print(f"[!] ERROR: Script not found: {script_path}")
            results.append((name, 1, 0.0))
            continue

        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script_path)])
        duration = time.perf_counter() - t0

        results.append((name, proc.returncode, duration))

    total_time = time.perf_counter() - t_global_start

    print("\n" + "=" * 80)
    print("  FINAL MASTER AUDIT SUMMARY REPORT")
    print("=" * 80)
    
    all_passed = True
    for name, code, dur in results:
        status = "\033[92mPASSED (100%)\033[0m" if code == 0 else "\033[91mFAILED\033[0m"
        if code != 0:
            all_passed = False
        print(f"  • {name:<42} : {status} in {dur:.2f}s")

    print("-" * 80)
    total_status = "\033[92mALL SUITES PASSED — PRODUCTION READY\033[0m" if all_passed else "\033[91mAUDIT FAILED — ISSUES DETECTED\033[0m"
    print(f"  OVERALL RESULT: {total_status} (Total Time: {total_time:.2f}s)")
    print("=" * 80 + "\n")

    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())