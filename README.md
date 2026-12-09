# Amazon Product Review Sentiment Analysis

An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline that classifies Amazon product reviews into sentiment categories (`Positive`, `Negative`, and `Neutral`) using TF-IDF feature extraction and Scikit-learn.

## Project Overview
- **Dataset:** `cleaned_reviews.csv` (17,340 product reviews with review text and 1–5 star ratings)
- **Label Mapping:** Review scores converted into sentiment classes (`>= 4` → `Positive`, `<= 2` → `Negative`, `3` → `Neutral`)
- **Feature Extraction:** TF-IDF Vectorization (`TfidfVectorizer`) after text normalization and stopword removal with NLTK
- **Model & Artifacts:** Trained Scikit-learn classifier serialized alongside the TF-IDF vectorizer (`sentiment_model.pkl` and `tfidf_vectorizer.pkl`)

## Repository Structure
- `sentiment_analysis.py` — Main script covering data loading, preprocessing, TF-IDF vectorization, model training, evaluation, visualization, and inference
- `cleaned_reviews.csv` — Cleaned Amazon product review dataset
- `sentiment_model.pkl` — Trained sentiment classification model
- `tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer

## Model Evaluation (Test Split: 3,465 Reviews)
- **Overall Accuracy:** `61.36%`
- **Positive Class (`2,203` samples):** Precision `0.66` | Recall `0.85` | F1-Score `0.74`
- **Negative Class (`1,039` samples):** Precision `0.40` | Recall `0.24` | F1-Score `0.30`
- **Weighted Average F1-Score:** `0.56`

### Key Observation
Because positive reviews make up the majority of the dataset, the baseline classifier leans toward predicting `Positive`. Future improvements include applying `class_weight="balanced"`, testing Logistic Regression / LinearSVC / Naive Bayes comparisons, or framing the task as binary (`Positive` vs. `Negative`) classification.

## Tech Stack
- **Language:** Python 3
- **Libraries:** Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy nltk scikit-learn matplotlib seaborn
