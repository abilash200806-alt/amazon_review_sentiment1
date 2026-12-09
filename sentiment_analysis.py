
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("cleaned_reviews.csv")

print("Dataset loaded successfully!")
print(df.head())

# Check dataset columns
print("\nColumns:", df.columns.tolist())

# Change these column names if your CSV uses different names
TEXT_COLUMN = "cleaned_review"
RATING_COLUMN = "review_score"

# Remove missing values
df = df.dropna(subset=[TEXT_COLUMN, RATING_COLUMN])

# Convert ratings into sentiment
def get_sentiment(score):
    if score >= 4:
        return "Positive"
    elif score <= 2:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df[RATING_COLUMN].apply(get_sentiment)

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["Cleaned_Text"] = df[TEXT_COLUMN].apply(clean_text)

# Remove empty reviews
df = df[df["Cleaned_Text"] != ""]

# Display sentiment distribution
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

# Prepare input and output
X = df["Cleaned_Text"]
y = df["Sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF feature extraction
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Prediction
y_pred = model.predict(X_test_tfidf)

# Model evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
labels = ["Positive", "Negative", "Neutral"]

cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("Amazon Review Sentiment Analysis")
plt.tight_layout()
plt.show()

# Sentiment distribution chart
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sentiment", hue="Sentiment",
              order=labels, palette="Set2", legend=False)
plt.title("Amazon Product Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.show()

# Predict new reviews
def predict_sentiment(review):
    cleaned = clean_text(review)
    vectorized = tfidf.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    confidence = max(probabilities) * 100

    print("\nReview:", review)
    print("Sentiment:", prediction)
    print("Confidence:", round(confidence, 2), "%")

# Test examples
predict_sentiment("This product is excellent and amazing")
predict_sentiment("Very bad quality and waste of money")
predict_sentiment("The product is average")

# Save trained model
import pickle

with open("sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("\nModel saved successfully!")
