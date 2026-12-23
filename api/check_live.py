"""Check a deployed API from the command line (DEP-08 / DEP-10).

    python -m api.check_live https://tunis-heat-api.onrender.com

The first call can take about a minute on Render's free plan (the service sleeps after
15 minutes without traffic).
"""

from __future__ import annotations

import sys
import time

import requests


def check(base_url: str, timeout: float = 120.0) -> bool:
    base = base_url.rstrip("/")
    t0 = time.time()
    h = requests.get(f"{base}/health", timeout=timeout)
    print(f"GET /health -> {h.status_code} in {time.time() - t0:.1f}s: {h.text[:200]}")
    t0 = time.time()
    p = requests.post(f"{base}/predict", json={"city": "tunis"}, timeout=timeout)
    print(f"POST /predict -> {p.status_code} in {time.time() - t0:.1f}s: {p.text[:400]}")
    bad = requests.post(f"{base}/predict", json={"city": "paris"}, timeout=timeout)
    print(f"POST /predict (bad city) -> {bad.status_code}")
    return h.status_code == 200 and p.status_code == 200 and bad.status_code == 422


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m api.check_live <base-url>")
    sys.exit(0 if check(sys.argv[1]) else 1)
