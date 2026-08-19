# -*- coding: utf-8 -*-
"""
AIWAF False Positive Validation Suite
Tests benign user journeys across storefront, searching, shopping cart, reviews, and forms.
Every test case must return an ALLOWED status (200 OK / 302 Found) and never 403 Forbidden.
"""

from __future__ import annotations

import os
import sys
import time
from typing import NamedTuple
import httpx

GATEWAY_URL = "http://127.0.0.1:8000"

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

class BenignCase(NamedTuple):
    name: str
    method: str
    path: str
    params: dict | None = None
    data: dict | None = None
    json_body: dict | None = None
    headers: dict | None = None
    description: str = ""

BENIGN_TEST_CASES = [
    # ─── 1. STOREFRONT NAVIGATION & CATALOG ──────────────────────────────────
    BenignCase(
        name="HOMEPAGE_VISIT",
        method="GET",
        path="/",
        description="Landing page load with standard browser headers",
    ),
    BenignCase(
        name="PRODUCT_DETAIL_LOOKUP",
        method="GET",
        path="/product/1",
        description="Single product detail view by ID",
    ),
    BenignCase(
        name="CATEGORY_FILTERING",
        method="GET",
        path="/products",
        params={"cat": "Electronics", "sort": "pop"},
        description="Filtering inventory by category and sorting by popularity",
    ),

    # ─── 2. SEARCH & PROSE WITH SPECIAL CHARACTERS ───────────────────────────
    BenignCase(
        name="SEARCH_WITH_APOSTROPHE",
        method="GET",
        path="/products",
        params={"q": "men's running shoes"},
        description="Search query containing natural apostrophes",
    ),
    BenignCase(
        name="SEARCH_EXACT_MATCH_QUOTES",
        method="GET",
        path="/products",
        params={"q": '"wireless headphones" pro'},
        description="Search query using double quotes for exact keyword matching",
    ),
    BenignCase(
        name="SEARCH_HYPHENATED_SKU",
        method="GET",
        path="/products",
        params={"q": "ORD-2026-X89"},
        description="Search by order or product SKU pattern",
    ),
    BenignCase(
        name="SEARCH_SPECIAL_SYMBOLS",
        method="GET",
        path="/products",
        params={"q": "100% cotton T-shirt & socks (size M)"},
        description="Product query with %, &, +, and parentheses",
    ),

    # ─── 3. CART & CHECKOUT OPERATIONS ───────────────────────────────────────
    BenignCase(
        name="CART_ADD_STANDARD",
        method="POST",
        path="/cart/add",
        data={"product_id": "2", "qty": "1"},
        description="Standard form POST to add an item to shopping cart",
    ),
    BenignCase(
        name="CART_UPDATE_ZERO",
        method="POST",
        path="/cart/update",
        data={"product_id": "2", "qty": "0"},
        description="Removing an item by setting quantity to 0",
    ),
    BenignCase(
        name="CHECKOUT_FORM_SUBMISSION",
        method="POST",
        path="/checkout",
        data={
            "full_name": "O'Connor, Sarah-Jane",
            "email": "sarah.oconnor@example.com",
            "address": "Apt 4B, 123 St. John's Lane",
            "city": "San Francisco",
            "zip": "94103",
            "card_num": "4242424242424242",
            "exp": "12/28",
            "cvv": "123",
        },
        description="Order checkout with apostrophes, hyphens, and commas in address",
    ),

    # ─── 4. AUTHENTICATION & REGISTRATION ────────────────────────────────────
    BenignCase(
        name="USER_LOGIN_CLEAN",
        method="POST",
        path="/login",
        data={"username": "admin", "password": "admin123"},
        description="Clean standard administrator login",
    ),
    BenignCase(
        name="USER_LOGIN_COMPLEX_PASS",
        method="POST",
        path="/login",
        data={"username": "john", "password": "Passw0rd!#$2026"},
        description="User login with strong password containing special characters",
    ),
    BenignCase(
        name="USER_REGISTRATION",
        method="POST",
        path="/register",
        data={
            "name": "Jane Doe-Smith",
            "email": "jane.smith+shopping@company.co.uk",
            "username": "janesmith2026",
            "password": "Secure_Password!99",
        },
        description="Account registration with plus-addressed email and special characters",
    ),

    # ─── 5. REVIEWS & MARKDOWN FEEDBACK ──────────────────────────────────────
    BenignCase(
        name="REVIEW_WITH_MARKDOWN",
        method="POST",
        path="/product/1/review",
        data={
            "rating": "5",
            "text": "Great headphones! **Pros:** - Lightweight - Long battery (> 20h) **Cons:** None so far.",
        },
        description="Customer review using markdown formatting (asterisks, dashes, greater-than)",
    ),
    BenignCase(
        name="COUPON_CODE_ENTRY",
        method="GET",
        path="/products",
        params={"coupon": "SUMMER_SALE_50%_OFF"},
        description="Applying coupon code with underscores and percent symbol",
    ),
]

def run_tests() -> int:
    print("\n" + "=" * 80)
    print("  AIWAF FALSE POSITIVE VALIDATION SUITE (BENIGN TRAFFIC)")
    print(f"  Target Gateway: {GATEWAY_URL}")
    print("=" * 80)

    # 1. Unban 127.0.0.1 explicitly and reset state
    try:
        httpx.delete(f"{GATEWAY_URL}/waf/unban/127.0.0.1", timeout=3.0)
        httpx.get(f"{GATEWAY_URL}/waf/reset", timeout=3.0)
    except Exception:
        pass

    try:
        r = httpx.get(f"{GATEWAY_URL}/health", headers=BROWSER_HEADERS, timeout=3.0)
        if r.status_code != 200:
            print(f"[!] Warning: Gateway health status {r.status_code}")
    except Exception as e:
        print(f"[X] FATAL: Cannot connect to AIWAF Gateway at {GATEWAY_URL}: {e}")
        return 1

    total = len(BENIGN_TEST_CASES)
    passed_count = 0
    client = httpx.Client(timeout=5.0, follow_redirects=False, headers=BROWSER_HEADERS)

    for i, test in enumerate(BENIGN_TEST_CASES, 1):
        url = f"{GATEWAY_URL}{test.path}"
        req_headers = {**BROWSER_HEADERS, **(test.headers or {})}
        t0 = time.perf_counter()
        try:
            resp = client.request(
                method=test.method,
                url=url,
                params=test.params,
                data=test.data,
                json=test.json_body,
                headers=req_headers,
            )
            lat = (time.perf_counter() - t0) * 1000
            status = resp.status_code

            if status != 403:
                passed_count += 1
                tag = f"\033[92m[ALLOWED {status} - PASS]\033[0m"
            else:
                block_reason = resp.headers.get("x-aiwaf-reason") or resp.headers.get("x-aiwaf-blocked-by") or "Unknown"
                tag = f"\033[91m[BLOCKED 403 ({block_reason}) - FALSE POSITIVE!]\033[0m"

            print(f"[{i:02d}/{total:02d}] {tag} {test.name:<28} | {test.description} ({lat:.1f}ms)")

        except Exception as err:
            print(f"[{i:02d}/{total:02d}] \033[91m[ERROR]\033[0m {test.name:<28} | {err}")

    fpr = ((total - passed_count) / total) * 100
    print("\n" + "-" * 80)
    print(f"  PASSED BENIGN CASES: {passed_count}/{total}")
    print(f"  FALSE POSITIVE RATE: {fpr:.2f}%")
    print("=" * 80 + "\n")

    return 0 if passed_count == total else 1

if __name__ == "__main__":
    sys.exit(run_tests())