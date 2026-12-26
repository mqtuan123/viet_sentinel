import logging
import time

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    PredictRequest,
    BatchPredictRequest,
    PredictResponse,
    BatchPredictResponse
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

MODEL_PATH = BASE_DIR / "models" / "phobert-base"


# Load model when application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting VietSentinel API...")

    service = SentimentModelService(
        model_path=str(MODEL_PATH),
        max_length=256
    )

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


# Single prediction
@app.post(
    "/predict",
    response_model=PredictResponse
)
def predict(
    request: PredictRequest,
    http_request: Request
):

    start_time = time.perf_counter()

    try:

        service = http_request.app.state.model_service

        results = service.predict([request.text])

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Prediction completed | inference_time=%.2f ms",
            inference_time
        )

        return PredictResponse(
            prediction=results[0],
            inference_time_ms=round(inference_time, 2)
        )

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )


# Batch prediction
@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse
)
def predict_batch(
    request: BatchPredictRequest,
    http_request: Request
):

    start_time = time.perf_counter()

    try:

        service = http_request.app.state.model_service

        results = service.predict(request.texts)

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Batch prediction completed | batch_size=%d | inference_time=%.2f ms",
            len(request.texts),
            inference_time
        )

        return BatchPredictResponse(
            predictions=results,
            inference_time_ms=round(inference_time, 2)
        )

    except Exception:

        logger.exception("Batch prediction failed")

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