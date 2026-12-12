from pathlib import Path
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "reviews.csv"
MODEL_PATH = ROOT / "model" / "sentiment_pipeline.joblib"

def main():
    data = pd.read_csv(DATA_PATH).dropna(subset=["text", "sentiment"])
    data["text"] = data["text"].astype(str).str.strip()
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
    data = data[data["text"] != ""]

    required = {"positive", "negative", "neutral"}
    if not required.issubset(set(data["sentiment"].unique())):
        raise ValueError("Dataset must contain positive, negative and neutral labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["sentiment"],
        test_size=0.25, random_state=42, stratify=data["sentiment"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
