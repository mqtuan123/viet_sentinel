import logging
import time
import os

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Query

from api.schemas import (
    PredictRequest,
    BatchPredictRequest,
    PredictResponse,
    BatchPredictResponse
)

from database.db import (
    init_db,
    get_predictions,
    get_request_count,
    get_prediction_count,
    save_prediction,
    save_batch_predictions
)


from api.model_service import SentimentModelService


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# Model path
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "phobert-base")
    )
)


# Load model when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting VietSentinel API...")

    # 1. Initialize database
    init_db()

    # 2. Initialize model service
    service = SentimentModelService(
        model_path=str(MODEL_PATH),
        max_length=256
    )

    # 3. Load model
    try:
        service.load_model()

        app.state.model_service = service

        logger.info("VietSentinel API is ready")

        yield

    finally:
        logger.info("Shutting down VietSentinel API")


app = FastAPI(
    title="VietSentinel AI",
    description="Vietnamese Sentiment Analysis API powered by fine-tuned PhoBERT",
    version="1.0.0",
    lifespan=lifespan
)



@app.post(
    "/predict",
    response_model=PredictResponse
)
def predict(
    request: PredictRequest,
    http_request: Request
):

    request_start = time.perf_counter()

    try:

        service = http_request.app.state.model_service

        # 1. Run inference
        inference_start = time.perf_counter()

        results = service.predict([request.text])

        inference_time = (
            time.perf_counter() - inference_start
        ) * 1000

        prediction = results[0]

        # 2. Convert prediction to dictionary
        if hasattr(prediction, "model_dump"):
            prediction = prediction.model_dump()
        elif hasattr(prediction, "dict"):
            prediction = prediction.dict()

        # 3. Prepare data for SQLite
        result_to_save = {
            "prediction": prediction,
            "inference_time_ms": round(
                inference_time, 2
            ),
            "request_latency_ms": round(
                (time.perf_counter() - request_start) * 1000,
                2
            )
        }

        # 4. Save prediction
        request_id = save_prediction(
            result_to_save
        )

        logger.info(
            "Prediction saved | request_id=%s | "
            "inference_time=%.2f ms",
            request_id,
            inference_time
        )

        # 5. Return API response
        return PredictResponse(
            prediction=prediction,
            inference_time_ms=round(
                inference_time, 2
            )
        )

    except Exception:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )



@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse
)
def predict_batch(
    request: BatchPredictRequest,
    http_request: Request
):

    request_start = time.perf_counter()

    try:

        service = http_request.app.state.model_service

        # 1. Run batch inference
        inference_start = time.perf_counter()

        results = service.predict(request.texts)

        inference_time = (
            time.perf_counter() - inference_start
        ) * 1000

        # 2. Convert predictions to dictionaries
        predictions = []

        for prediction in results:

            if hasattr(prediction, "model_dump"):
                prediction = prediction.model_dump()

            elif hasattr(prediction, "dict"):
                prediction = prediction.dict()

            predictions.append(prediction)

        # 3. Prepare data for SQLite
        batch_result = {
            "predictions": predictions,
            "inference_time_ms": round(
                inference_time, 2
            ),
            "request_latency_ms": round(
                (time.perf_counter() - request_start) * 1000,
                2
            )
        }

        # 4. Save batch predictions
        request_id = save_batch_predictions(
            batch_result
        )

        logger.info(
            "Batch prediction saved | request_id=%s | "
            "batch_size=%d | inference_time=%.2f ms",
            request_id,
            len(predictions),
            inference_time
        )

        # 5. Return API response
        return BatchPredictResponse(
            predictions=predictions,
            inference_time_ms=round(
                inference_time, 2
            )
        )

    except Exception:

        logger.exception(
            "Batch prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal batch prediction error"
        )


# Health check
@app.get("/health")
def health_check(request: Request):

    service = getattr(
        request.app.state,
        "model_service",
        None
    )

    return {
        "status": "healthy" if service and service.model is not None else "not_ready"
    }

@app.get("/history")
def prediction_history(
    limit: int = Query(default=100, ge=1, le=1000)
):
    return {
        "items": get_predictions(limit=limit)
    }


@app.get("/stats")
def database_statistics():
    return {
        "total_requests": get_request_count(),
        "total_predictions": get_prediction_count()
    }