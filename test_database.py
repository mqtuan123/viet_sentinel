import json
from database.db import (
    init_db,
    save_prediction,
    save_batch_predictions,
    get_predictions,
    get_request_count,
    get_prediction_count
)


# 1. Initialize database
init_db()


# 2. Test single prediction
single_result = {
    "prediction": {
        "text": "Sản phẩm rất tốt",
        "label": "Positive",
        "confidence": 0.998,
        "probabilities": {
            "Negative": 0.001,
            "Neutral": 0.001,
            "Positive": 0.998
        }
    },
    "inference_time_ms": 55.78,
    "request_latency_ms": 77.49
}

request_id = save_prediction(single_result)

print("Single request saved:", request_id)


# 3. Test batch prediction
batch_result = {
    "predictions": [
        {
            "text": "Sản phẩm tốt",
            "label": "Positive",
            "confidence": 0.99,
            "probabilities": {
                "Negative": 0.005,
                "Neutral": 0.005,
                "Positive": 0.99
            }
        },
        {
            "text": "Chất lượng tệ",
            "label": "Negative",
            "confidence": 0.98,
            "probabilities": {
                "Negative": 0.98,
                "Neutral": 0.01,
                "Positive": 0.01
            }
        }
    ],
    "inference_time_ms": 48.55,
    "request_latency_ms": 54.89
}

request_id = save_batch_predictions(batch_result)

print("Batch request saved:", request_id)


# 4. Retrieve history
print("\nPREDICTION HISTORY")

history = get_predictions(limit=10)

for item in history:
    print(
        item["id"],
        item["label"],
        item["confidence"],
        item["text"]
    )


# 5. Statistics
print("\nDATABASE STATISTICS")

print("Total requests:", get_request_count())

print("Total predictions:", get_prediction_count())
