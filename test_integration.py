
import requests
from uuid import uuid4


BASE_URL = "http://127.0.0.1:8000"


def run_integration_test():

    print("=" * 55)
    print("VIETSENTINEL E2E BACKEND INTEGRATION TEST")
    print("=" * 55)

    # 1. Health check
    response = requests.get(
        f"{BASE_URL}/health",
        timeout=10
    )

    assert response.status_code == 200

    health = response.json()

    assert health["status"] == "healthy"

    print("[PASS] FastAPI health check")

    # 2. Capture initial statistics
    before = requests.get(
        f"{BASE_URL}/stats",
        timeout=10
    ).json()

    # Unique marker for database verification
    marker = uuid4().hex[:8]

    # 3. Single prediction
    single_text = (
        f"E2E_SINGLE_{marker} - San pham rat tot"
    )

    response = requests.post(
        f"{BASE_URL}/predict",
        json={"text": single_text},
        timeout=60
    )

    response.raise_for_status()

    single = response.json()

    assert "prediction" in single
    assert "label" in single["prediction"]
    assert "confidence" in single["prediction"]

    print("[PASS] Single prediction")

    # 4. Batch prediction
    batch_texts = [
        f"E2E_BATCH_A_{marker} - San pham tot",
        f"E2E_BATCH_B_{marker} - Chat luong te",
        f"E2E_BATCH_C_{marker} - Dich vu binh thuong"
    ]

    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={"texts": batch_texts},
        timeout=60
    )

    response.raise_for_status()

    batch = response.json()

    assert len(batch["predictions"]) == 3

    print("[PASS] Batch prediction")

    # 5. Check database statistics
    after = requests.get(
        f"{BASE_URL}/stats",
        timeout=10
    ).json()

    request_delta = (
        after["total_requests"]
        - before["total_requests"]
    )

    prediction_delta = (
        after["total_predictions"]
        - before["total_predictions"]
    )

    assert request_delta == 2, (
        f"Expected 2 new requests, got {request_delta}"
    )

    assert prediction_delta == 4, (
        f"Expected 4 new predictions, got {prediction_delta}"
    )

    print("[PASS] Database statistics")

    # 6. Verify history
    history = requests.get(
        f"{BASE_URL}/history",
        params={"limit": 1000},
        timeout=10
    ).json()

    items = history["items"]

    saved_texts = {
        str(item.get("text", ""))
        for item in items
    }

    expected_texts = {
        single_text,
        *batch_texts
    }

    missing = expected_texts - saved_texts

    assert not missing, (
        f"Predictions missing from history: {missing}"
    )

    print("[PASS] Prediction history persistence")

    print("\nFINAL STATISTICS")
    print("Total requests:", after["total_requests"])
    print("Total predictions:", after["total_predictions"])

    print("\nALL INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    run_integration_test()
