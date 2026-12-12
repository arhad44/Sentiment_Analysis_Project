from pathlib import Path
import sqlite3
from datetime import datetime, timezone

import joblib
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "sentiment_pipeline.joblib"
DB_PATH = ROOT / "sentiment_history.db"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found. Run: python model/train_model.py")
model = joblib.load(MODEL_PATH)

def init_db():
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS analyses ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "review TEXT NOT NULL, sentiment TEXT NOT NULL, created_at TEXT NOT NULL)"
        )

def save_analysis(review, sentiment):
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "INSERT INTO analyses (review, sentiment, created_at) VALUES (?, ?, ?)",
            (review, sentiment, datetime.now(timezone.utc).isoformat(timespec="seconds"))
        )

def recent_history(limit=10):
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT review, sentiment, created_at FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [dict(row) for row in rows]

init_db()

@app.route("/", methods=["GET", "POST"])
def home():
    result, review, error = None, "", None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter some text before analysing."
        elif len(review) > 5000:
            error = "Please keep your text under 5,000 characters."
        else:
            prediction = model.predict([review])[0]
            scores = model.predict_proba([review])[0]
            result = {"sentiment": prediction, "confidence": round(float(max(scores)) * 100, 1)}
            save_analysis(review, prediction)

    return render_template(
        "index.html", result=result, review=review,
        error=error, history=recent_history()
    )

if __name__ == "__main__":
    app.run(debug=True)
