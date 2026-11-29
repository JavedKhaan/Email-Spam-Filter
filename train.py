"""Train a reusable, leakage-aware SMS spam classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset.csv"
MODEL_PATH = ROOT / "spam_classifier.joblib"
METRICS_PATH = ROOT / "evaluation_metrics.json"

def load_dataset(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"Category", "Message"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df[["Category", "Message"]].dropna().copy()
    df["Category"] = df["Category"].astype(str).str.strip().str.lower()
    df["Message"] = df["Message"].astype(str).str.strip()
    df = df[df["Category"].isin(["ham", "spam"])]
    df = df[df["Message"].ne("")].drop_duplicates().reset_index(drop=True)
    if df["Category"].nunique() != 2:
        raise ValueError("Dataset must contain both ham and spam classes.")
    return df

def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                 ngram_range=(1, 2), min_df=2,
                                 max_features=30000, sublinear_tf=True)),
        ("classifier", MultinomialNB(alpha=0.5)),
    ])

def main():
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["Message"], df["Category"], test_size=0.20,
        random_state=42, stratify=df["Category"])
    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "dataset_rows_after_cleaning": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_recall": float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "spam_f1": float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "confusion_matrix_labels": ["ham", "spam"],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["ham", "spam"]).tolist(),
        "classification_report": classification_report(y_test, predictions, labels=["ham", "spam"], zero_division=0, output_dict=True),
    }
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Held-out test results")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Spam precision: {metrics['spam_precision']:.4f}")
    print(f"Spam recall: {metrics['spam_recall']:.4f}")
    print(f"Spam F1: {metrics['spam_f1']:.4f}")
    print("Confusion matrix (true rows, predicted columns; ham, spam):")
    print(metrics["confusion_matrix"])
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")

if __name__ == "__main__":
    main()
