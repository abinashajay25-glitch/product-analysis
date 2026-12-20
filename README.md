# Amazon Product Review Sentiment Analysis

An end-to-end **Machine Learning & NLP** project that analyzes real Amazon product reviews and classifies each review as **Positive** or **Negative**, featuring a complete training/evaluation script, Google Colab notebook, saved model artifact, and interactive **Streamlit** web interface.

---

## Project Description & Objectives

E-commerce platforms receive massive volumes of customer feedback every day. This project builds an interpretable, beginner-friendly NLP pipeline to:

1. Load and clean a **real, publicly available** Amazon Product Reviews dataset.
2. Convert star ratings into binary sentiment labels (`4–5` = Positive, `1–2` = Negative, `3` = Neutral removed).
3. Extract text features using **TF-IDF (unigrams + bigrams)** without data leakage.
4. Train and compare **Multinomial Naive Bayes** and **Logistic Regression** inside Scikit-learn `Pipeline` objects.
5. Deploy the best-performing model (`models/sentiment_model.joblib`) through a clean **Streamlit** app.

## Technologies Used

- **Python 3.10+** (tested on **Python 3.13.5**)
- **Pandas & NumPy** — Data loading, cleaning, and label mapping
- **Scikit-learn** — `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `Pipeline`, and evaluation metrics
- **Joblib** — Model serialization (`models/sentiment_model.joblib`)
- **Matplotlib & Seaborn** — EDA and confusion matrix visualizations
- **Streamlit** — Interactive web interface (`app.py`)
- **Google Colab / Jupyter Notebook** — Interactive exploration notebook

## Dataset Source & Download Instructions

- **Source:** [`SetFit/amazon_reviews_multi_en`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) on Hugging Face (`train.jsonl`, real English Amazon product reviews with 1–5 star ratings).
- **Automatic download:** Simply run `python train_model.py` — if `data/train.jsonl` is missing, the script downloads it automatically from Hugging Face (`~47.4 MB`).
- **Manual download:** Download `train.jsonl` from the Hugging Face link above and save it inside `data/train.jsonl`.
- **Custom CSV support:** You can also pass your own CSV file containing review text and star ratings:
  ```bash
  python train_model.py --data path/to/your_reviews.csv
  ```

> Raw dataset files inside `data/` are excluded via `.gitignore` to keep the GitHub repository lightweight.

## Project Structure

```text
amazon-review-sentiment-analysis/
├── app.py                              # Interactive Streamlit web UI
├── train_model.py                      # End-to-end training, evaluation & EDA script
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── models/
│   └── sentiment_model.joblib          # Trained Logistic Regression Pipeline (0.56 MB)
├── notebooks/
│   └── sentiment_analysis.ipynb        # Google Colab / Jupyter notebook
└── outputs/
    ├── class_distribution.png          # Positive vs Negative distribution chart
    ├── review_length_distribution.png  # Word-count histogram
    ├── confusion_matrices.png          # Side-by-side test-set confusion matrices
    └── evaluation_metrics.json         # Machine-readable audit of real metrics
```

## Installation Steps

1. Clone the repository and open the folder:
   ```bash
   git clone https://github.com/abinashajay25-glitch/product-analysis.git
   cd product-analysis
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run the Application

### 1. Train & Evaluate Models (optional — trained model is already included)
```bash
python train_model.py
```

### 2. Launch the Streamlit Web App
```bash
streamlit run app.py
```
Open the local URL shown in the terminal (usually `http://localhost:8501`), type or click a sample review, and press **Predict Sentiment**.

## Model Training Process

1. **Preprocessing (`clean_text`):** HTML entity decoding, HTML tag removal, lowercasing, special character cleanup (preserving apostrophes for contractions), and whitespace normalization.
2. **Dataset Audit (`data/train.jsonl`):**
   - Initial raw records: **200,000** (`40,000` per star rating 1–5; `0` missing text/ratings)
   - Neutral 3-star reviews removed: **40,000**
   - Duplicate cleaned reviews removed: **955**
   - Final clean binary dataset: **159,045** (`79,641` Negative / `79,404` Positive)
3. **Train-Test Split:** **80% train (`127,236` reviews) / 20% test (`31,809` reviews)** using `random_state=42` and `stratify=y` *before* fitting `TfidfVectorizer` (zero data leakage).
4. **Feature Extraction:** `TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True)`.
5. **Models Compared:** `MultinomialNB(alpha=0.5)` vs. `LogisticRegression(max_iter=1000, random_state=42)`.

## Actual Evaluation Results

Evaluated on the **31,809-review held-out test set** (`outputs/evaluation_metrics.json`):

| Model | Accuracy | Precision (Positive) | Recall (Positive) | F1-score (Positive) |
| --- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | `89.02%` | `0.8933` | `0.8859` | `0.8896` |
| **Logistic Regression (Selected)** | **`90.46%`** | **`0.9122`** | **`0.8952`** | **`0.9036`** |

**Confusion Matrices** (`rows = Actual [Neg, Pos]`, `cols = Predicted [Neg, Pos]`):

- **Multinomial Naive Bayes:** `[[14,248, 1,680], [1,812, 14,069]]`
- **Logistic Regression:** `[[14,559, 1,369], [1,665, 14,216]]`

### Sample Predictions on Unseen Reviews

| # | Predicted Sentiment | Confidence | Sample Review |
| :---: | :---: | :---: | --- |
| 1 | `Positive` | `91.9%` | *"Absolutely love these headphones! Crystal clear sound and the battery lasts all week."* |
| 2 | `Negative` | `99.2%` | *"Terrible quality. It stopped working after two days and customer support ignored my message."* |
| 3 | `Positive` | `100.0%` | *"Great value for the price. Fast shipping and sturdy packaging, highly recommend!"* |
| 4 | `Negative` | `100.0%` | *"Do not waste your money. Cheap plastic, arrives damaged, completely disappointed."* |
| 5 | `Positive` | `99.1%` | *"Not bad at all, works exactly as described and fits my desk nicely."* |
| 6 | `Negative` | `98.1%` | *"The screen flickers constantly and feels way too flimsy for the cost."* |

## Screenshots & Visualizations

### Class Distribution (Positive vs. Negative)
![Class Distribution](outputs/class_distribution.png)

### Review Length Distribution
![Review Length Distribution](outputs/review_length_distribution.png)

### Test-Set Confusion Matrices
![Confusion Matrices](outputs/confusion_matrices.png)

*(Tip: After running `streamlit run app.py`, add a screenshot of the live web UI here as `outputs/streamlit_app.png`.)*

## Future Improvements

- Add a **Neutral / Mixed** 3-class mode using the original 3-star reviews.
- Inspect top positive/negative TF-IDF feature weights to explain *why* a review was predicted a certain way.
- Benchmark transformer models (e.g., DistilBERT) against Logistic Regression for sarcasm and subtle phrasing.
- Support batch CSV upload inside the Streamlit UI for analyzing hundreds of reviews at once.
