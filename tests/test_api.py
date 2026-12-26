
import pytest
from fastapi.testclient import TestClient

from api.main import app, SentimentModelService


@pytest.fixture
def client(monkeypatch):

    # Mock model loading
    def mock_load_model(self):
        self.model = object()

    # Mock prediction
    def mock_predict(self, texts):

        return [
            {
                "text": text,
                "label": "positive",
                "confidence": 0.95,
                "probabilities": {
                    "negative": 0.02,
                    "neutral": 0.03,
                    "positive": 0.95
                }
            }
            for text in texts
        ]

    monkeypatch.setattr(
        SentimentModelService,
        "load_model",
        mock_load_model
    )

    monkeypatch.setattr(
        SentimentModelService,
        "predict",
        mock_predict
    )

    with TestClient(app) as test_client:
        yield test_client


# 1. Test health check
def test_health_check(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# 2. Test single prediction
def test_predict(client):

    response = client.post(
        "/predict",
        json={"text": "Sản phẩm rất tốt"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"]["label"] == "positive"
    assert data["prediction"]["confidence"] == 0.95
    assert data["inference_time_ms"] >= 0


# 3. Test empty text
def test_predict_empty_text(client):

    response = client.post(
        "/predict",
        json={"text": "   "}
    )

    assert response.status_code == 422


# 4. Test missing text
def test_predict_missing_text(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


# 5. Test batch prediction
def test_batch_predict(client):

    response = client.post(
        "/predict/batch",
        json={
            "texts": [
                "Sản phẩm tốt",
                "Chất lượng tệ",
                "Bình thường"
            ]
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["predictions"]) == 3
    assert data["inference_time_ms"] >= 0


# 6. Test empty batch
def test_batch_predict_empty(client):

    response = client.post(
        "/predict/batch",
        json={"texts": []}
    )

    assert response.status_code == 422


# 7. Test batch exceeding limit
def test_batch_predict_exceed_limit(client):

    response = client.post(
        "/predict/batch",
        json={"texts": ["Sản phẩm tốt"] * 101}
    )

    assert response.status_code == 422


# 8. Test empty text inside batch
def test_batch_predict_contains_empty_text(client):

    response = client.post(
        "/predict/batch",
        json={
            "texts": [
                "Sản phẩm tốt",
                "   ",
                "Chất lượng tệ"
            ]
        }
    )

    assert response.status_code == 422


# 9. Test text exceeding max length
def test_predict_exceed_max_length(client):

    response = client.post(
        "/predict",
        json={"text": "a" * 5001}
    )

    assert response.status_code == 422
