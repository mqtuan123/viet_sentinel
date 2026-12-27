from typing import Any

import pandas as pd
import streamlit as st


SENTIMENT_LABELS = [
    "Positive",
    "Neutral",
    "Negative"
]


def render_page_header(
    title: str,
    description: str
) -> None:
    """Render a consistent page header."""

    st.title(title)
    st.caption(description)


def render_api_status(status: dict[str, Any]) -> None:
    """Display FastAPI connection status."""

    if status.get("status") == "ok":
        st.success("Backend API is connected.")

    elif status.get("status") == "unavailable":
        st.error("Backend API is unavailable.")

        if status.get("error"):
            st.caption(status["error"])

    else:
        st.warning(
            f"Backend status: {status.get('status', 'Unknown')}"
        )


def render_prediction_result(
    result: dict[str, Any]
) -> None:
    """Display the result of a single prediction."""

    prediction = result.get("prediction", result)

    label = prediction.get("label", "Unknown")
    confidence = float(
        prediction.get("confidence", 0)
    )

    text = prediction.get("text", "")

    if confidence > 1:
        confidence /= 100

    confidence = max(0.0, min(confidence, 1.0))

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Sentiment",
            value=label
        )

    with col2:
        st.metric(
            label="Confidence",
            value=f"{confidence * 100:.2f}%"
        )

    if text:
        st.write("**Input text:**")
        st.info(text)

    if label == "Positive":
        st.success("The predicted sentiment is Positive.")

    elif label == "Negative":
        st.error("The predicted sentiment is Negative.")

    elif label == "Neutral":
        st.warning("The predicted sentiment is Neutral.")

    probabilities = prediction.get(
        "probabilities", {}
    )

    if probabilities:

        st.subheader("Class Probabilities")

        probability_data = []

        for sentiment in SENTIMENT_LABELS:

            value = float(
                probabilities.get(sentiment, 0)
            )

            if value > 1:
                value /= 100

            probability_data.append({
                "Sentiment": sentiment,
                "Probability": value
            })

        probability_df = pd.DataFrame(
            probability_data
        )

        st.bar_chart(
            probability_df.set_index("Sentiment"),
            y="Probability"
        )

        for item in probability_data:

            st.write(
                f"{item['Sentiment']}: "
                f"{item['Probability'] * 100:.2f}%"
            )

    col1, col2 = st.columns(2)

    with col1:
        inference_time = result.get(
            "inference_time_ms"
        )

        if inference_time is not None:
            st.metric(
                "Inference Time",
                f"{float(inference_time):.2f} ms"
            )

    with col2:
        latency = result.get(
            "request_latency_ms"
        )

        if latency is not None:
            st.metric(
                "Request Latency",
                f"{float(latency):.2f} ms"
            )


def render_prediction_table(
    predictions: list[dict[str, Any]]
) -> None:
    """Display batch prediction results."""

    if not predictions:
        st.info("No predictions available.")
        return

    rows = []

    for item in predictions:

        prediction = item.get(
            "prediction", item
        )

        rows.append({
            "Text": prediction.get("text", ""),
            "Sentiment": prediction.get("label", "Unknown"),
            "Confidence": float(
                prediction.get("confidence", 0)
            )
        })

    df = pd.DataFrame(rows)

    df["Confidence"] = df["Confidence"].apply(
        lambda value: (
            value / 100 if value > 1 else value
        )
    )

    st.dataframe(
        df.style.format({
            "Confidence": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )


def render_metric_cards(
    total_requests: int,
    total_predictions: int,
    average_confidence: float,
    average_inference_time: float | None = None
) -> None:
    """Render dashboard KPI metrics."""

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Requests",
        f"{total_requests:,}"
    )

    col2.metric(
        "Total Predictions",
        f"{total_predictions:,}"
    )

    col3.metric(
        "Average Confidence",
        f"{average_confidence * 100:.2f}%"
    )

    if average_inference_time is not None:

        st.metric(
            "Average Inference Time",
            f"{average_inference_time:.2f} ms"
        )


def render_empty_state(message: str) -> None:
    """Display an empty-state message."""

    st.info(message)
