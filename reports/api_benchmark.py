"""Benchmark the VietSentinel API from the host machine.

Run while Docker Compose is up:
    python reports/api_benchmark.py

The API persists every request, so this benchmark will add rows to SQLite.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests


BASE_URL = os.getenv("BENCHMARK_BASE_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_SECONDS = int(os.getenv("BENCHMARK_TIMEOUT", "180"))

# Keep the first benchmark modest. Increase only after this completes reliably.
SINGLE_REQUESTS = 15
SINGLE_CONCURRENCY = (1, 2, 4)

BATCH_REQUESTS = 5
BATCH_CONCURRENCY = (1, 2)
BATCH_TEXTS = [
    "Sản phẩm rất tốt, tôi rất hài lòng.",
    "Chất lượng bình thường, không có gì đặc biệt.",
    "Dịch vụ quá tệ, tôi không hài lòng.",
]

SINGLE_PAYLOAD = {"text": "Sản phẩm rất tốt, tôi rất hài lòng."}

OUTPUT_FILE = Path(__file__).resolve().parent / "api_benchmark.csv"


CSV_FIELDS = [
    "scenario",
    "endpoint",
    "concurrency",
    "total_requests",
    "successful_requests",
    "failed_requests",
    "error_rate_pct",
    "avg_latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "avg_server_inference_ms",
    "throughput_requests_per_sec",
    "throughput_samples_per_sec",
    "elapsed_sec",
    "error_messages",
]


def percentile(values: list[float], percentile_value: float) -> float:
    """Nearest-rank percentile; returns 0 for an empty collection."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile_value * len(ordered)) - 1)
    return ordered[index]


def check_health() -> None:
    url = f"{BASE_URL}/health"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        body = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"Cannot reach API health endpoint {url}: {exc}") from exc

    if body.get("status") != "healthy":
        raise RuntimeError(f"API is reachable but model is not healthy: {body}")


def send_request(
    endpoint: str,
    payload: dict[str, Any],
    expected_key: str,
) -> dict[str, Any]:
    """Send one request and return client latency plus server inference time."""
    started = time.perf_counter()
    try:
        response = requests.post(
            f"{BASE_URL}{endpoint}",
            json=payload,
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()

        if expected_key not in body:
            raise ValueError(
                f"Response does not contain '{expected_key}': {body}"
            )

        if expected_key == "predictions" and not isinstance(body[expected_key], list):
            raise ValueError("The 'predictions' response field is not a list")
        if expected_key == "prediction" and not isinstance(body[expected_key], dict):
            raise ValueError("The 'prediction' response field is not an object")

        latency_ms = (time.perf_counter() - started) * 1000
        server_inference_ms = float(body.get("inference_time_ms", 0.0))
        return {
            "success": True,
            "latency_ms": latency_ms,
            "server_inference_ms": server_inference_ms,
            "error": "",
        }

    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return {
            "success": False,
            "latency_ms": latency_ms,
            "server_inference_ms": 0.0,
            "error": str(exc),
        }


def run_case(
    *,
    scenario: str,
    endpoint: str,
    payload: dict[str, Any],
    expected_key: str,
    total_requests: int,
    concurrency: int,
    samples_per_request: int,
) -> dict[str, Any]:
    print(
        f"Running {scenario}: {total_requests} requests, "
        f"concurrency={concurrency} ...",
        flush=True,
    )

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(
            executor.map(
                lambda _: send_request(endpoint, payload, expected_key),
                range(total_requests),
            )
        )
    elapsed_sec = time.perf_counter() - started

    successful = [item for item in results if item["success"]]
    failed = [item for item in results if not item["success"]]
    successful_latencies = [item["latency_ms"] for item in successful]
    inference_times = [
        item["server_inference_ms"]
        for item in successful
        if item["server_inference_ms"] > 0
    ]

    success_count = len(successful)
    failed_count = len(failed)
    error_rate_pct = (failed_count / total_requests * 100) if total_requests else 0.0

    row = {
        "scenario": scenario,
        "endpoint": endpoint,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "successful_requests": success_count,
        "failed_requests": failed_count,
        "error_rate_pct": round(error_rate_pct, 2),
        "avg_latency_ms": round(
            sum(successful_latencies) / len(successful_latencies), 2
        ) if successful_latencies else 0.0,
        "p50_latency_ms": round(percentile(successful_latencies, 0.50), 2),
        "p95_latency_ms": round(percentile(successful_latencies, 0.95), 2),
        "avg_server_inference_ms": round(
            sum(inference_times) / len(inference_times), 2
        ) if inference_times else 0.0,
        "throughput_requests_per_sec": round(
            success_count / elapsed_sec, 3
        ) if elapsed_sec > 0 else 0.0,
        "throughput_samples_per_sec": round(
            success_count * samples_per_request / elapsed_sec, 3
        ) if elapsed_sec > 0 else 0.0,
        "elapsed_sec": round(elapsed_sec, 2),
        "error_messages": " || ".join(
            dict.fromkeys(item["error"] for item in failed if item["error"])
        )[:1000],
    }

    print(
        "  result: "
        f"success={success_count}/{total_requests}, "
        f"avg={row['avg_latency_ms']} ms, "
        f"p95={row['p95_latency_ms']} ms, "
        f"throughput={row['throughput_requests_per_sec']} req/s, "
        f"errors={row['error_rate_pct']}%",
        flush=True,
    )
    if row["error_messages"]:
        print(f"  errors: {row['error_messages']}", flush=True)

    return row


def main() -> int:
    print(f"VietSentinel API benchmark: {BASE_URL}")
    check_health()
    print("Health check: PASS")

    # Warm-up requests are excluded from the benchmark measurements.
    print("Warming up API (2 single + 1 batch request)...")
    warmup_single = send_request("/predict", SINGLE_PAYLOAD, "prediction")
    warmup_batch = send_request(
        "/predict/batch", {"texts": BATCH_TEXTS}, "predictions"
    )
    if not warmup_single["success"] or not warmup_batch["success"]:
        print(
            "Warm-up failed. Check API logs and endpoint request schemas.",
            file=sys.stderr,
        )
        print(warmup_single, file=sys.stderr)
        print(warmup_batch, file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []

    for concurrency in SINGLE_CONCURRENCY:
        rows.append(
            run_case(
                scenario="single",
                endpoint="/predict",
                payload=SINGLE_PAYLOAD,
                expected_key="prediction",
                total_requests=SINGLE_REQUESTS,
                concurrency=concurrency,
                samples_per_request=1,
            )
        )

    for concurrency in BATCH_CONCURRENCY:
        rows.append(
            run_case(
                scenario=f"batch_{len(BATCH_TEXTS)}_texts",
                endpoint="/predict/batch",
                payload={"texts": BATCH_TEXTS},
                expected_key="predictions",
                total_requests=BATCH_REQUESTS,
                concurrency=concurrency,
                samples_per_request=len(BATCH_TEXTS),
            )
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nBenchmark completed. CSV saved to: {OUTPUT_FILE}")
    print("Note: benchmark calls are saved by the API and increase SQLite counts.")

    if any(row["failed_requests"] > 0 for row in rows):
        print("WARNING: at least one scenario had failed requests.")
        return 2

    print("All benchmark requests succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
