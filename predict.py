"""Predict a message label using the trained pipeline."""
import argparse
from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "spam_classifier.joblib"

def predict_message(message, model_path=MODEL_PATH):
    if not message.strip():
        raise ValueError("Message cannot be empty.")
    if not model_path.exists():
        raise FileNotFoundError("Model missing. Run python train.py first.")
    model = joblib.load(model_path)
    label = str(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]
    confidence = float(probabilities[list(model.classes_).index(label)])
    return label, confidence

def main():
    parser = argparse.ArgumentParser(description="Classify a message as spam or ham.")
    parser.add_argument("message", help="Message text to classify.")
    args = parser.parse_args()
    label, confidence = predict_message(args.message)
    print(f"Prediction: {label.upper()}")
    print(f"Model confidence: {confidence:.1%}")
    print("This is a model estimate, not a guarantee.")

if __name__ == "__main__":
    main()
