from typing import Any

import pandas as pd


SENTIMENT_LABELS = [
    "Positive",
    "Neutral",
    "Negative"
]


def extract_history_items(
    history_response: Any
) -> list[dict[str, Any]]:
    """Extract prediction records from API response."""

    if isinstance(history_response, list):
        return history_response

    if not isinstance(history_response, dict):
        return []

    for key in ["items", "predictions", "history", "data"]:

        value = history_response.get(key)

        if isinstance(value, list):
            return value

    return []


def build_analytics(
    history_response: Any,
    stats_response: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Calculate analytics from prediction history.

    Expected history fields:
        text
        label
        confidence
        inference_time_ms (optional)
        request_latency_ms (optional)
        created_at (optional)
    """

    stats_response = stats_response or {}

    items = extract_history_items(
        history_response
    )

    normalized_items = []

    for item in items:

        if not isinstance(item, dict):
            continue

        # Support both direct prediction records
        # and records containing nested prediction.
        prediction = item.get("prediction", item)

        if not isinstance(prediction, dict):
            continue

        normalized_items.append({
            **item,
            "text": prediction.get(
                "text", item.get("text", "")
            ),
            "label": prediction.get(
                "label", item.get("label", "Unknown")
            ),
            "confidence": prediction.get(
                "confidence", item.get("confidence")
            ),
            "probabilities": prediction.get(
                "probabilities",
                item.get("probabilities", {})
            )
        })

    df = pd.DataFrame(normalized_items)

    if df.empty:

        df = pd.DataFrame(
            columns=[
                "text",
                "label",
                "confidence"
            ]
        )

    # Normalize sentiment labels.
    if "label" in df.columns:

        df["label"] = (
            df["label"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.capitalize()
        )

    # Normalize numeric fields.
    numeric_columns = [
        "confidence",
        "inference_time_ms",
        "request_latency_ms"
    ]

    for column in numeric_columns:

        if column not in df.columns:
            df[column] = pd.NA

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Confidence may be stored as either 0-1 or 0-100.
    percent_confidence = (
        df["confidence"] > 1
    )

    df.loc[
        percent_confidence,
        "confidence"
    ] /= 100

    df["confidence"] = df[
        "confidence"
    ].clip(0, 1)

    # Sentiment distribution.
    sentiment_counts = (
        df["label"]
        .value_counts()
        .reindex(
            SENTIMENT_LABELS,
            fill_value=0
        )
    )

    # Calculate average confidence.
    average_confidence = (
        float(df["confidence"].mean())
        if df["confidence"].notna().any()
        else 0.0
    )

    # Calculate performance metrics.
    average_inference_time = (
        float(df["inference_time_ms"].mean())
        if df["inference_time_ms"].notna().any()
        else None
    )

    average_request_latency = (
        float(df["request_latency_ms"].mean())
        if df["request_latency_ms"].notna().any()
        else None
    )

    # Statistics from backend.
    total_requests = int(
        stats_response.get(
            "total_requests",
            0
        )
    )

    total_predictions = int(
        stats_response.get(
            "total_predictions",
            len(df)
        )
    )

    # Use the history length if stats are unavailable.
    if "total_predictions" not in stats_response:
        total_predictions = len(df)

    # Parse prediction timestamps if available.
    if "created_at" in df.columns:

        df["created_at"] = pd.to_datetime(
            df["created_at"],
            errors="coerce"
        )

    return {
        "dataframe": df,
        "total_requests": total_requests,
        "total_predictions": total_predictions,
        "average_confidence": average_confidence,
        "average_inference_time": average_inference_time,
        "average_request_latency": average_request_latency,
        "sentiment_counts": sentiment_counts,
        "has_data": not df.empty
    }


def build_daily_predictions(
    df: pd.DataFrame
) -> pd.Series:
    """Build daily prediction counts."""

    if (
        df.empty
        or "created_at" not in df.columns
    ):
        return pd.Series(dtype="int64")

    valid_data = df.dropna(
        subset=["created_at"]
    )

    if valid_data.empty:
        return pd.Series(dtype="int64")

    daily_counts = (
        valid_data
        .set_index("created_at")
        .resample("D")
        .size()
    )

    daily_counts.name = "Predictions"

    return daily_counts
