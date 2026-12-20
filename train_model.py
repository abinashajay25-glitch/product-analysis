"""
Amazon Product Review Sentiment Analysis — Training & Evaluation Script

Loads the publicly available `SetFit/amazon_reviews_multi_en` dataset from
Hugging Face (real English Amazon product reviews with 1-5 star ratings),
cleans and preprocesses review text, generates EDA visualizations, trains
and compares Multinomial Naive Bayes vs. Logistic Regression using
Scikit-learn Pipelines (zero data leakage), evaluates both models honestly,
saves the best model to `models/sentiment_model.joblib`, and runs sample
predictions on unseen reviews.

Usage:
    python train_model.py
    python train_model.py --data data/train.jsonl
    python train_model.py --data path/to/your_amazon_reviews.csv
"""

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------------------
# Project Paths & Dataset Source
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "train.jsonl"
DATASET_URL = (
    "https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en/"
    "resolve/main/train.jsonl"
)
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_OUTPUT_PATH = OUTPUTS_DIR / "evaluation_metrics.json"


# ---------------------------------------------------------------------------
# Text Preprocessing Function (shared by train_model.py and app.py)
# ---------------------------------------------------------------------------

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
SPECIAL_CHARS_PATTERN = re.compile(r"[^a-z0-9\s']")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text):
    """
    Clean a raw product review string for TF-IDF feature extraction.

    Steps:
      1. Convert input to string and decode HTML entities (e.g., '&amp;' -> '&').
      2. Remove HTML tags (e.g., '<br />').
      3. Convert all letters to lowercase so 'Good' and 'good' match.
      4. Remove unwanted punctuation/special characters (keep letters, digits,
         and apostrophes for contractions like "don't").
      5. Collapse multiple spaces/newlines into single spaces and trim edges.
    """
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    text = html.unescape(text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = text.lower()
    text = SPECIAL_CHARS_PATTERN.sub(" ", text)
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Dataset Loading & Label Preparation
# ---------------------------------------------------------------------------

def download_dataset(destination=DEFAULT_DATA_PATH, url=DATASET_URL):
    """Download the public Amazon Reviews JSONL file if it is not present."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading public dataset from:\n  {url}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with destination.open("wb") as file_handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file_handle.write(chunk)
    print(f"Saved dataset to: {destination} ({destination.stat().st_size:,} bytes)\n")
    return destination


def load_raw_dataset(data_path):
    """
    Load a JSONL or CSV Amazon reviews file and standardize core columns.

    Supports:
      - `SetFit/amazon_reviews_multi_en` JSONL (`text`, `label` where 0..4 -> 1..5 stars)
      - Standard Kaggle/public CSVs containing review text + star rating columns
    """
    data_path = Path(data_path)
    if not data_path.exists():
        if data_path.resolve() == DEFAULT_DATA_PATH.resolve():
            download_dataset(data_path)
        else:
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

    if data_path.suffix.lower() in (".jsonl", ".json"):
        df = pd.read_json(data_path, lines=True)
    else:
        df = pd.read_csv(data_path)

    # Identify review text column.
    text_candidates = ["text", "review_body", "Text", "reviewText", "reviews.text", "review"]
    text_col = next((c for c in text_candidates if c in df.columns), None)
    if text_col is None:
        raise ValueError(f"Could not find a review text column in: {list(df.columns)}")

    # Identify rating column and normalize to 1-5 star scale.
    if "label" in df.columns and df["label"].dropna().between(0, 4).all():
        rating_series = pd.to_numeric(df["label"], errors="coerce") + 1
        rating_col_used = "label (0-4 mapped to 1-5 stars)"
    else:
        rating_candidates = [
            "rating", "star_rating", "Score", "overall", "reviews.rating", "stars"
        ]
        rating_col = next((c for c in rating_candidates if c in df.columns), None)
        if rating_col is None:
            raise ValueError(f"Could not find a rating column in: {list(df.columns)}")
        rating_series = pd.to_numeric(df[rating_col], errors="coerce")
        rating_col_used = rating_col

    standardized = pd.DataFrame({
        "review_text": df[text_col],
        "rating": rating_series,
    })

    print(f"Loaded {len(standardized):,} raw records from {data_path.name}")
    print(f"Detected text column   : '{text_col}'")
    print(f"Detected rating column : '{rating_col_used}'")
    return standardized


def prepare_binary_sentiment_data(raw_df):
    """
    Convert 1-5 star ratings into binary sentiment labels and clean the data.

    Rules:
      - Rating 4-5 -> Positive
      - Rating 1-2 -> Negative
      - Rating 3   -> Neutral (removed for binary classification)
    """
    df = raw_df.copy()
    initial_rows = len(df)
    missing_text = int(df["review_text"].isna().sum())
    missing_rating = int(df["rating"].isna().sum())

    # Drop missing text or missing/out-of-range ratings.
    df = df.dropna(subset=["review_text", "rating"]).copy()
    df["rating"] = df["rating"].astype(int)
    df = df[df["rating"].between(1, 5)].copy()

    rating_counts_before = df["rating"].value_counts().sort_index().to_dict()

    # Remove neutral 3-star reviews for binary classification.
    neutral_count = int((df["rating"] == 3).sum())
    df = df[df["rating"] != 3].copy()

    # Assign binary sentiment label.
    df["sentiment"] = np.where(df["rating"] >= 4, "Positive", "Negative")

    # Clean review text.
    df["cleaned_text"] = df["review_text"].apply(clean_text)

    # Remove empty reviews after cleaning.
    empty_after_clean = int((df["cleaned_text"] == "").sum())
    df = df[df["cleaned_text"] != ""].copy()

    # Remove exact duplicate cleaned reviews (keeping first occurrence).
    duplicates_removed = int(df.duplicated(subset=["cleaned_text"]).sum())
    df = df.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)

    df["word_count"] = df["cleaned_text"].str.split().str.len()

    prep_stats = {
        "initial_rows": int(initial_rows),
        "missing_text_dropped": missing_text,
        "missing_rating_dropped": missing_rating,
        "rating_counts_before_filter": {str(k): int(v) for k, v in rating_counts_before.items()},
        "neutral_3_star_removed": neutral_count,
        "empty_after_clean_removed": empty_after_clean,
        "duplicates_removed": duplicates_removed,
        "final_rows": int(len(df)),
        "class_distribution": {
            str(k): int(v) for k, v in df["sentiment"].value_counts().to_dict().items()
        },
        "avg_word_count": float(df["word_count"].mean()),
        "median_word_count": float(df["word_count"].median()),
    }
    return df, prep_stats


# ---------------------------------------------------------------------------
# Exploratory Data Analysis Charts
# ---------------------------------------------------------------------------

def generate_eda_charts(df, outputs_dir=OUTPUTS_DIR):
    """Save Positive vs. Negative class distribution and review length charts."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution chart
    counts = df["sentiment"].value_counts().reindex(["Positive", "Negative"])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#2E8B57", "#C0392B"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.55)
    total = int(counts.sum())
    for bar in bars:
        height = bar.get_height()
        pct = (height / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + total * 0.015,
            f"{int(height):,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Amazon Product Reviews: Positive vs. Negative Distribution", fontweight="bold", pad=12)
    ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Reviews")
    ax.set_ylim(0, max(counts.values) * 1.18)
    fig.tight_layout()
    fig.savefig(outputs_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Review length distribution chart (clipped at 99th percentile for readability)
    clip_max = int(np.percentile(df["word_count"], 99))
    fig, ax = plt.subplots(figsize=(9, 5))
    for sentiment, color in [("Positive", "#2E8B57"), ("Negative", "#C0392B")]:
        subset = df.loc[df["sentiment"] == sentiment, "word_count"].clip(upper=clip_max)
        ax.hist(subset, bins=40, alpha=0.55, label=sentiment, color=color, edgecolor="white")
    ax.axvline(
        df["word_count"].median(),
        color="#1F4E79",
        linestyle="--",
        linewidth=1.8,
        label=f"Median Length ({df['word_count'].median():.0f} words)",
    )
    ax.set_title(
        f"Review Length Distribution (Words, Capped at {clip_max} for Display)",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Number of Words per Review")
    ax.set_ylabel("Number of Reviews")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(outputs_dir / "review_length_distribution.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(eval_results, outputs_dir=OUTPUTS_DIR):
    """Plot side-by-side confusion matrices for both trained models."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    labels = ["Negative", "Positive"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, (model_name, res) in zip(axes, eval_results.items()):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{model_name}\n(Accuracy: {res['accuracy'] * 100:.2f}%)", fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Sentiment")
        ax.set_ylabel("Actual Sentiment")

    fig.suptitle("Test-Set Confusion Matrices (80/20 Stratified Split)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(outputs_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Model Training & Evaluation
# ---------------------------------------------------------------------------

def build_models():
    """Return Scikit-learn Pipelines pairing TF-IDF with each classifier."""
    return {
        "Multinomial Naive Bayes": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "Logistic Regression": Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }


def train_and_evaluate(df):
    """Split data (80/20 stratified), train both pipelines, and evaluate them."""
    X = df["cleaned_text"]
    y = df["sentiment"]

    # Strict featurization ordering: split BEFORE fitting TfidfVectorizer.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"\nTrain set size : {len(X_train):,} reviews (80%)")
    print(f"Test set size  : {len(X_test):,} reviews (20%)")

    models = build_models()
    eval_results = {}
    trained_pipelines = {}

    for name, pipeline in models.items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, pos_label="Positive"))
        rec = float(recall_score(y_test, y_pred, pos_label="Positive"))
        f1 = float(f1_score(y_test, y_pred, pos_label="Positive"))
        cm = confusion_matrix(y_test, y_pred, labels=["Negative", "Positive"])
        report_str = classification_report(y_test, y_pred, digits=4)

        eval_results[name] = {
            "accuracy": acc,
            "precision_positive": prec,
            "recall_positive": rec,
            "f1_positive": f1,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_str,
        }
        trained_pipelines[name] = pipeline

        print(f"--- {name} Results ---")
        print(f"Accuracy  : {acc * 100:.2f}%")
        print(f"Precision : {prec:.4f} (Positive)")
        print(f"Recall    : {rec:.4f} (Positive)")
        print(f"F1-score  : {f1:.4f} (Positive)")
        print("Confusion Matrix [rows=Actual (Neg, Pos), cols=Pred (Neg, Pos)]:")
        print(cm)
        print(report_str)

    # Select best model based on F1-score (breaking ties with accuracy).
    best_model_name = max(
        eval_results.keys(),
        key=lambda m: (eval_results[m]["f1_positive"], eval_results[m]["accuracy"]),
    )
    print(f"Selected best model: {best_model_name} (F1={eval_results[best_model_name]['f1_positive']:.4f})")

    split_info = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_distribution": {str(k): int(v) for k, v in y_train.value_counts().to_dict().items()},
        "test_distribution": {str(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
    }
    return trained_pipelines[best_model_name], best_model_name, eval_results, split_info


# ---------------------------------------------------------------------------
# Prediction Function (also imported by app.py)
# ---------------------------------------------------------------------------

def predict_sentiment(review, model=None, model_path=MODEL_OUTPUT_PATH):
    """
    Predict sentiment ('Positive' or 'Negative') for any unseen product review.

    Returns a dictionary containing:
      - `sentiment`  : 'Positive' or 'Negative'
      - `confidence` : float probability (0.0 to 1.0) if supported by the model, else None
      - `cleaned`    : preprocessed text passed into the pipeline
    """
    if not isinstance(review, str) or not clean_text(review):
        raise ValueError("Please enter a valid non-empty review containing words or digits.")

    if model is None:
        artifact = joblib.load(model_path)
        pipeline = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    else:
        pipeline = model["pipeline"] if isinstance(model, dict) else model

    cleaned = clean_text(review)
    predicted_label = str(pipeline.predict([cleaned])[0])

    confidence = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([cleaned])[0]
        classes = list(pipeline.classes_)
        pred_idx = classes.index(predicted_label)
        confidence = float(probs[pred_idx])

    return {
        "sentiment": predicted_label,
        "confidence": confidence,
        "cleaned": cleaned,
    }


def save_model_artifact(pipeline, best_model_name, eval_results, prep_stats, split_info):
    """Save the trained Scikit-learn Pipeline and metadata cleanly via joblib."""
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "model_name": best_model_name,
        "dataset_source": "SetFit/amazon_reviews_multi_en (Hugging Face, train.jsonl)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_metrics": {
            "accuracy": eval_results[best_model_name]["accuracy"],
            "precision_positive": eval_results[best_model_name]["precision_positive"],
            "recall_positive": eval_results[best_model_name]["recall_positive"],
            "f1_positive": eval_results[best_model_name]["f1_positive"],
        },
        "training_rows": split_info["train_size"],
        "test_rows": split_info["test_size"],
    }
    joblib.dump(artifact, MODEL_OUTPUT_PATH, compress=3)
    size_mb = MODEL_OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved model artifact to: {MODEL_OUTPUT_PATH} ({size_mb:.2f} MB)")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "dataset_source": artifact["dataset_source"],
        "trained_at_utc": artifact["trained_at_utc"],
        "preprocessing": prep_stats,
        "split": split_info,
        "models": eval_results,
        "selected_model": best_model_name,
    }
    METRICS_OUTPUT_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to: {METRICS_OUTPUT_PATH}")
    return artifact


def run_sample_predictions(artifact):
    """Test the selected model on unseen sample product reviews."""
    sample_reviews = [
        "Absolutely love these headphones! Crystal clear sound and the battery lasts all week.",
        "Terrible quality. It stopped working after two days and customer support ignored my message.",
        "Great value for the price. Fast shipping and sturdy packaging, highly recommend!",
        "Do not waste your money. Cheap plastic, arrives damaged, completely disappointed.",
        "Not bad at all, works exactly as described and fits my desk nicely.",
        "The screen flickers constantly and feels way too flimsy for the cost.",
    ]

    print("\n" + "=" * 72)
    print("SAMPLE PREDICTIONS ON UNSEEN REVIEWS")
    print("=" * 72)
    for idx, review in enumerate(sample_reviews, start=1):
        result = predict_sentiment(review, model=artifact)
        conf_str = (
            f"{result['confidence'] * 100:.1f}%"
            if result["confidence"] is not None
            else "N/A"
        )
        print(f"{idx}. [{result['sentiment']:<8} | Confidence: {conf_str:>5}] {review}")
    print("=" * 72)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate Amazon Product Review Sentiment Analysis models."
    )
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path to a JSONL or CSV Amazon product reviews dataset.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    raw_df = load_raw_dataset(args.data)
    df, prep_stats = prepare_binary_sentiment_data(raw_df)

    print("\n" + "=" * 72)
    print("PREPROCESSING SUMMARY")
    print("=" * 72)
    print(f"Initial raw rows               : {prep_stats['initial_rows']:,}")
    print(f"Missing text dropped           : {prep_stats['missing_text_dropped']:,}")
    print(f"Missing ratings dropped        : {prep_stats['missing_rating_dropped']:,}")
    print(f"Neutral 3-star reviews removed : {prep_stats['neutral_3_star_removed']:,}")
    print(f"Empty after cleaning removed   : {prep_stats['empty_after_clean_removed']:,}")
    print(f"Duplicate cleaned text removed : {prep_stats['duplicates_removed']:,}")
    print(f"Final clean binary dataset     : {prep_stats['final_rows']:,}")
    print(f"Class distribution             : {prep_stats['class_distribution']}")
    print(f"Avg / Median word count        : {prep_stats['avg_word_count']:.1f} / {prep_stats['median_word_count']:.0f}")
    print("=" * 72)

    generate_eda_charts(df)
    best_pipeline, best_name, eval_results, split_info = train_and_evaluate(df)
    plot_confusion_matrices(eval_results)
    artifact = save_model_artifact(best_pipeline, best_name, eval_results, prep_stats, split_info)
    run_sample_predictions(artifact)


if __name__ == "__main__":
    main()
