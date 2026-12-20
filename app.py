"""
Amazon Product Review Sentiment Analysis — Streamlit Web App

Provides an interactive, beginner-friendly UI for predicting whether an
Amazon product review is Positive or Negative using the trained Scikit-learn
pipeline saved in `models/sentiment_model.joblib`.

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import joblib
import streamlit as st

from train_model import MODEL_OUTPUT_PATH, clean_text, predict_sentiment


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Cached Model Loader
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading trained sentiment model...")
def load_model_artifact(model_path):
    """Load the saved Scikit-learn pipeline and metadata once per session."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Example Reviews for Quick Testing
# ---------------------------------------------------------------------------

EXAMPLE_REVIEWS = {
    "Positive Example": (
        "Absolutely love these headphones! Crystal clear sound and the battery lasts all week."
    ),
    "Negative Example": (
        "Terrible quality. It stopped working after two days and customer support ignored my message."
    ),
    "Tricky Negation Example": (
        "Not bad at all, works exactly as described and fits my desk nicely."
    ),
}


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------

def main():
    st.title("🛍️ Amazon Product Review Sentiment Analyzer")
    st.write(
        "Enter any product review below to predict whether its sentiment is "
        "**Positive** or **Negative** using a trained Machine Learning model."
    )

    artifact = load_model_artifact(MODEL_OUTPUT_PATH)

    if artifact is None:
        st.error(
            "Trained model file not found at `models/sentiment_model.joblib`. "
            "Please run `python train_model.py` first to train and save the model."
        )
        st.stop()

    # Display real model metadata and evaluation metrics in the sidebar.
    with st.sidebar:
        st.header("Model Details")
        if isinstance(artifact, dict):
            st.markdown(f"**Selected Model:** `{artifact.get('model_name', 'Unknown')}`")
            st.markdown(f"**Dataset:** {artifact.get('dataset_source', 'Public Amazon Reviews')}")
            metrics = artifact.get("best_metrics", {})
            if metrics:
                st.subheader("Test-Set Performance")
                col_a, col_b = st.columns(2)
                col_a.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
                col_b.metric("F1-score", f"{metrics['f1_positive']:.4f}")
                col_c, col_d = st.columns(2)
                col_c.metric("Precision", f"{metrics['precision_positive']:.4f}")
                col_d.metric("Recall", f"{metrics['recall_positive']:.4f}")
            st.caption(
                f"Train rows: {artifact.get('training_rows', 0):,} | "
                f"Test rows: {artifact.get('test_rows', 0):,}"
            )
        st.markdown("---")
        st.info(
            "Tip: Ratings **4–5** were labeled **Positive**, **1–2** were labeled "
            "**Negative**, and neutral **3-star** reviews were removed."
        )

    # Quick-fill sample buttons.
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = ""

    st.caption("Try a quick sample review:")
    cols = st.columns(len(EXAMPLE_REVIEWS))
    for col, (label, text) in zip(cols, EXAMPLE_REVIEWS.items()):
        if col.button(label, use_container_width=True):
            st.session_state["review_input"] = text

    review_text = st.text_area(
        "Product Review",
        key="review_input",
        height=150,
        placeholder="Example: Great build quality, fast delivery, and works even better than expected!",
    )

    predict_clicked = st.button("Predict Sentiment", type="primary", use_container_width=True)

    if predict_clicked:
        cleaned_preview = clean_text(review_text)
        if not cleaned_preview:
            st.warning("Please enter a product review with valid text before predicting.")
        else:
            result = predict_sentiment(review_text, model=artifact)
            sentiment = result["sentiment"]
            confidence = result["confidence"]

            st.subheader("Prediction Result")
            if sentiment == "Positive":
                st.success(f"**Predicted Sentiment: {sentiment} 👍**")
            else:
                st.error(f"**Predicted Sentiment: {sentiment} 👎**")

            if confidence is not None:
                st.metric("Model Confidence", f"{confidence * 100:.2f}%")
                st.progress(min(max(confidence, 0.0), 1.0))
                st.caption(
                    "Confidence reflects the model's predicted class probability "
                    "for this review based on TF-IDF word/phrase patterns."
                )

            with st.expander("See Preprocessed Review Text"):
                st.code(result["cleaned"], language="text")


if __name__ == "__main__":
    main()
