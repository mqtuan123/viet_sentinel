from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Vietnamese text for sentiment analysis"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Text cannot be empty")

        return value


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze"
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned = [text.strip() for text in values]

        if any(not text for text in cleaned):
            raise ValueError("Texts cannot contain empty strings")

        if any(len(text) > 5000 for text in cleaned):
            raise ValueError("Each text must not exceed 5000 characters")

        return cleaned


class PredictionResult(BaseModel):
    text: str
    label: str
    confidence: float
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    prediction: PredictionResult
    inference_time_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[PredictionResult]
    inference_time_ms: float