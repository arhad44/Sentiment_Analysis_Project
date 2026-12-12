# MCA Capstone: Sentiment Analysis System

A three-class NLP web application using TF-IDF, Logistic Regression, Flask, and SQLite.

## Features
- Predicts positive, negative, or neutral sentiment.
- Displays the highest class score as an estimated confidence.
- Stores the latest analyses in a local SQLite database.
- Responsive HTML/CSS interface.

## Windows installation and run
Open VS Code terminal in this project folder and run:

```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
python model/train_model.py
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Dataset warning
The included CSV is a tiny illustrative dataset to test the complete workflow only. Its test accuracy is not suitable as a research result. For final MCA evaluation, replace it with a larger, appropriately licensed dataset with enough examples for all three classes. Report per-class precision, recall, F1-score, and a confusion matrix. The displayed confidence is not a guarantee of correctness.

Run all commands from the project root. Flask debug mode is for local development only.
