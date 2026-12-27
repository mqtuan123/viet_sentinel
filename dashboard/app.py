import requests
import pandas as pd
import streamlit as st

from dashboard.api_client import VietSentinelAPI

from dashboard.components import (
    render_page_header,
    render_api_status,
    render_prediction_result,
    render_prediction_table,
    render_metric_cards,
    render_empty_state
)

from dashboard.analytics import (
    extract_history_items,
    build_analytics,
    build_daily_predictions
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VietSentinel AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. API CLIENT
# ==========================================

@st.cache_resource
def get_api_client():
    """Create a reusable API client."""

    return VietSentinelAPI()


api = get_api_client()


# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.title("🛡️ VietSentinel AI")

    st.caption(
        "Vietnamese Sentiment Analysis System"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Single Prediction",
            "Batch Prediction",
            "Prediction History",
            "Analytics"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("Backend Status")

    health_status = api.health_check()

    render_api_status(health_status)

    st.divider()

    st.caption(
        "Powered by PhoBERT"
    )


# ==========================================
# 4. HOME PAGE
# ==========================================

if page == "Home":

    render_page_header(
        "VietSentinel AI",
        "Vietnamese Sentiment Analysis Dashboard"
    )

    st.markdown(
        """
        Welcome to **VietSentinel AI**.

        This platform uses PhoBERT to classify
        Vietnamese text into three sentiment categories:

        - Positive
        - Neutral
        - Negative
        """
    )

    st.divider()

    st.subheader("System Architecture")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🧠 PhoBERT")
        st.caption(
            "Vietnamese sentiment classification model"
        )

    with col2:
        st.markdown("### ⚡ FastAPI")
        st.caption(
            "Backend inference service"
        )

    with col3:
        st.markdown("### 🗄️ SQLite")
        st.caption(
            "Prediction history and statistics"
        )

    if health_status.get("status") == "ok":

        st.success(
            "VietSentinel AI backend is ready."
        )

    else:

        st.warning(
            "Start the FastAPI backend to use predictions."
        )


# ==========================================
# 5. SINGLE PREDICTION
# ==========================================

elif page == "Single Prediction":

    render_page_header(
        "Single Prediction",
        "Analyze the sentiment of one Vietnamese review."
    )

    with st.form("single_prediction_form"):

        text = st.text_area(
            "Input Vietnamese text",
            placeholder=(
                "Ví dụ: Sản phẩm rất tốt, "
                "chất lượng tuyệt vời!"
            ),
            height=150
        )

        submitted = st.form_submit_button(
            "Analyze Sentiment",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not text.strip():

            st.warning(
                "Please enter some text."
            )

        else:

            try:

                with st.spinner(
                    "PhoBERT is analyzing your text..."
                ):

                    result = api.predict(
                        text.strip()
                    )

                st.session_state[
                    "last_single_prediction"
                ] = result

            except requests.RequestException as error:

                st.error(
                    f"Prediction API error: {error}"
                )

            except (ValueError, KeyError) as error:

                st.error(
                    f"Invalid prediction response: {error}"
                )

    # Display the latest prediction.
    last_result = st.session_state.get(
        "last_single_prediction"
    )

    if last_result:

        st.divider()

        render_prediction_result(
            last_result
        )


# ==========================================
# 6. BATCH PREDICTION
# ==========================================

elif page == "Batch Prediction":

    render_page_header(
        "Batch Prediction",
        "Analyze multiple Vietnamese reviews in one request."
    )

    st.caption(
        "Enter one review per line. Maximum: 100 reviews."
    )

    with st.form("batch_prediction_form"):

        texts_input = st.text_area(
            "Input reviews",
            placeholder=(
                "Sản phẩm rất tốt\n"
                "Chất lượng sản phẩm tệ\n"
                "Sản phẩm bình thường"
            ),
            height=250
        )

        submitted = st.form_submit_button(
            "Analyze Batch",
            type="primary",
            use_container_width=True
        )

    if submitted:

        texts = [
            line.strip()
            for line in texts_input.splitlines()
            if line.strip()
        ]

        if not texts:

            st.warning(
                "Please enter at least one review."
            )

        elif len(texts) > 100:

            st.warning(
                "Maximum batch size is 100 reviews."
            )

        else:

            try:

                with st.spinner(
                    f"Analyzing {len(texts)} reviews..."
                ):

                    result = api.predict_batch(
                        texts
                    )

                predictions = result.get(
                    "predictions", []
                )

                if len(predictions) != len(texts):
                    st.warning(
                        "The number of returned predictions "
                        "does not match the input count."
                    )

                st.session_state[
                    "last_batch_prediction"
                ] = result

            except requests.RequestException as error:

                st.error(
                    f"Batch prediction API error: {error}"
                )

            except ValueError as error:

                st.error(str(error))

            except (KeyError, TypeError) as error:

                st.error(
                    f"Invalid batch response: {error}"
                )

    # Display latest batch result.
    batch_result = st.session_state.get(
        "last_batch_prediction"
    )

    if batch_result:

        predictions = batch_result.get(
            "predictions", []
        )

        st.divider()

        st.subheader("Batch Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Predictions",
            len(predictions)
        )

        inference_time = batch_result.get(
            "inference_time_ms"
        )

        if inference_time is not None:

            col2.metric(
                "Inference Time",
                f"{float(inference_time):.2f} ms"
            )

        render_prediction_table(
            predictions
        )

        latency = batch_result.get(
            "request_latency_ms"
        )

        if latency is not None:

            st.caption(
                f"Request latency: {float(latency):.2f} ms"
            )


# ==========================================
# 7. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    render_page_header(
        "Prediction History",
        "View previously saved sentiment predictions."
    )

    limit = st.selectbox(
        "Number of records",
        [20, 50, 100, 500, 1000],
        index=2
    )

    if st.button(
        "Refresh History",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading prediction history..."
            ):

                history_response = api.get_history(
                    limit=limit
                )

            items = extract_history_items(
                history_response
            )

            if items:

                st.subheader(
                    f"Found {len(items)} records"
                )

                render_prediction_table(
                    items
                )

                history_df = pd.json_normalize(
                    items
                )

                with st.expander(
                    "View detailed records"
                ):

                    st.dataframe(
                        history_df,
                        use_container_width=True,
                        hide_index=True
                    )

            else:

                render_empty_state(
                    "No prediction history found."
                )

        except requests.RequestException as error:

            st.error(
                f"Cannot retrieve prediction history: {error}"
            )


# ==========================================
# 8. ANALYTICS DASHBOARD
# ==========================================

elif page == "Analytics":

    render_page_header(
        "Analytics Dashboard",
        "Monitor prediction statistics and model performance."
    )

    if st.button(
        "Refresh Analytics",
        type="primary"
    ):

        try:

            with st.spinner(
                "Loading analytics data..."
            ):

                history_response = api.get_history(
                    limit=1000
                )

                stats_response = api.get_statistics()

            analytics = build_analytics(
                history_response,
                stats_response
            )

            st.session_state[
                "analytics_data"
            ] = analytics

        except requests.RequestException as error:

            st.error(
                f"Cannot load analytics: {error}"
            )

    analytics = st.session_state.get(
        "analytics_data"
    )

    if analytics is None:

        st.info(
            "Click Refresh Analytics to load dashboard data."
        )

    else:

        st.divider()

        # ----------------------------------
        # 8.1 SYSTEM OVERVIEW
        # ----------------------------------

        st.subheader("System Overview")

        render_metric_cards(
            total_requests=analytics[
                "total_requests"
            ],
            total_predictions=analytics[
                "total_predictions"
            ],
            average_confidence=analytics[
                "average_confidence"
            ],
            average_inference_time=analytics[
                "average_inference_time"
            ]
        )

        col1, col2 = st.columns(2)

        with col1:

            latency = analytics[
                "average_request_latency"
            ]

            if latency is not None:

                st.metric(
                    "Average Request Latency",
                    f"{latency:.2f} ms"
                )

        with col2:

            confidence = analytics[
                "average_confidence"
            ]

            st.metric(
                "Average Model Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.divider()

        # ----------------------------------
        # 8.2 SENTIMENT DISTRIBUTION
        # ----------------------------------

        st.subheader("Sentiment Distribution")

        if analytics["has_data"]:

            sentiment_counts = analytics[
                "sentiment_counts"
            ]

            chart_col, table_col = st.columns(2)

            with chart_col:

                st.bar_chart(
                    sentiment_counts.rename(
                        "Number of Predictions"
                    )
                )

            with table_col:

                sentiment_df = (
                    sentiment_counts
                    .rename("Count")
                    .reset_index()
                )

                sentiment_df.columns = [
                    "Sentiment",
                    "Count"
                ]

                st.dataframe(
                    sentiment_df,
                    use_container_width=True,
                    hide_index=True
                )

        else:

            st.info(
                "No prediction data available for sentiment analysis."
            )

        st.divider()

        # ----------------------------------
        # 8.3 CONFIDENCE ANALYSIS
        # ----------------------------------

        st.subheader("Confidence Analysis")

        df = analytics["dataframe"]

        if (
            not df.empty
            and df["confidence"].notna().any()
        ):

            confidence_df = df[
                ["confidence"]
            ].dropna().copy()

            confidence_df["Confidence Range"] = pd.cut(
                confidence_df["confidence"],
                bins=[0, 0.7, 0.9, 1.0],
                labels=[
                    "Low (<70%)",
                    "Medium (70-90%)",
                    "High (90-100%)"
                ],
                include_lowest=True
            )

            confidence_distribution = (
                confidence_df[
                    "Confidence Range"
                ]
                .value_counts()
                .reindex(
                    [
                        "Low (<70%)",
                        "Medium (70-90%)",
                        "High (90-100%)"
                    ],
                    fill_value=0
                )
            )

            st.bar_chart(
                confidence_distribution.rename(
                    "Predictions"
                )
            )

        else:

            st.info(
                "Confidence data is not available."
            )

        st.divider()

        # ----------------------------------
        # 8.4 PERFORMANCE ANALYSIS
        # ----------------------------------

        st.subheader("Inference Performance")

        perf_col1, perf_col2 = st.columns(2)

        with perf_col1:

            inference_time = analytics[
                "average_inference_time"
            ]

            if inference_time is not None:

                st.metric(
                    "Average Inference Time",
                    f"{inference_time:.2f} ms"
                )

            else:

                st.metric(
                    "Average Inference Time",
                    "N/A"
                )

        with perf_col2:

            latency = analytics[
                "average_request_latency"
            ]

            if latency is not None:

                st.metric(
                    "Average Request Latency",
                    f"{latency:.2f} ms"
                )

            else:

                st.metric(
                    "Average Request Latency",
                    "N/A"
                )

        st.divider()

        # ----------------------------------
        # 8.5 DAILY PREDICTION TREND
        # ----------------------------------

        st.subheader("Prediction Trend")

        daily_predictions = build_daily_predictions(
            df
        )

        if not daily_predictions.empty:

            st.line_chart(
                daily_predictions
            )

        else:

            st.info(
                "Timestamp data is unavailable. "
                "Daily trend cannot be displayed."
            )

        st.divider()

        # ----------------------------------
        # 8.6 RAW DATA
        # ----------------------------------

        st.subheader("Prediction Records")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Download Analytics CSV",
            data=csv_data,
            file_name="vietsentinel_analytics.csv",
            mime="text/csv"
        )
