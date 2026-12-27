from dashboard.api_client import VietSentinelAPI

api = VietSentinelAPI()

# 1. Health check
print("HEALTH CHECK")
print(api.health_check())


# 2. Single prediction
print("\nSINGLE PREDICTION")

result = api.predict(
    "Sản phẩm rất tốt, chất lượng tuyệt vời"
)

print(result)


# 3. Batch prediction
print("\nBATCH PREDICTION")

texts = [
    "Sản phẩm rất tốt",
    "Chất lượng quá tệ",
    "Sản phẩm bình thường"
]

result = api.predict_batch(texts)

for prediction in result["predictions"]:
    print(
        prediction["label"],
        prediction["confidence"]
    )

print(
    "Inference time:",
    result["inference_time_ms"]
)

print(
    "Request latency:",
    result["request_latency_ms"]
)
