import time
import requests
import os

from typing import Any

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

TIMEOUT = int(
    os.getenv("API_TIMEOUT", "120")
)   


class VietSentinelAPI:

    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url.rstrip("/")

    def health_check(self) -> dict[str, Any]:
        """Check FastAPI health status."""

        try:
            response = requests.get(
                f"{self.base_url}/health",
                timeout=10
            )

            response.raise_for_status()

            return response.json()

        except requests.RequestException as e:
            return {
                "status": "unavailable",
                "error": str(e)
            }

    def predict(self, text: str) -> dict[str, Any]:
        """Predict sentiment for one review."""

        payload = {
            "text": text
        }

        start_time = time.perf_counter()

        response = requests.post(
            f"{self.base_url}/predict",
            json=payload,
            timeout=TIMEOUT
        )

        request_latency = (
            time.perf_counter() - start_time
        ) * 1000

        response.raise_for_status()

        result = response.json()

        result["request_latency_ms"] = round(
            request_latency, 2
        )

        return result

    def predict_batch(
        self,
        texts: list[str]
    ) -> dict[str, Any]:
        """Predict sentiment for multiple reviews."""

        if not texts:
            raise ValueError("Input texts cannot be empty")

        if len(texts) > 100:
            raise ValueError(
                "Maximum batch size is 100 reviews"
            )

        payload = {
            "texts": texts
        }

        start_time = time.perf_counter()

        response = requests.post(
            f"{self.base_url}/predict/batch",
            json=payload,
            timeout=TIMEOUT
        )

        request_latency = (
            time.perf_counter() - start_time
        ) * 1000

        response.raise_for_status()

        result = response.json()

        result["request_latency_ms"] = round(
            request_latency, 2
        )

        return result
    
    def get_history(
        self,
        limit: int = 100
    ) -> dict[str, Any]:
        """Retrieve prediction history."""

        response = requests.get(
            f"{self.base_url}/history",
            params={"limit": limit},
            timeout=TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    def get_statistics(self) -> dict[str, Any]:
        """Retrieve database statistics."""

        response = requests.get(
            f"{self.base_url}/stats",
            timeout=TIMEOUT
        )

        response.raise_for_status()

        return response.json()
