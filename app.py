"""Streamlit interface for the trained spam classifier."""
from pathlib import Path
import joblib
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "spam_classifier.joblib"
st.set_page_config(page_title="Email Spam Classifier", page_icon="✉️")
st.title("Email / SMS Spam Classifier")
st.write("Enter a message to classify it as spam or ham (not spam).")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.warning("Trained model not found. Run python train.py first.")
    st.stop()

model = load_model()
message = st.text_area("Message", height=160, placeholder="Type or paste a message...")
if st.button("Classify message", type="primary"):
    if not message.strip():
        st.error("Please enter a message first.")
    else:
        label = str(model.predict([message])[0])
        probabilities = model.predict_proba([message])[0]
        confidence = float(probabilities[list(model.classes_).index(label)])
        if label == "spam":
            st.error("Prediction: SPAM")
        else:
            st.success("Prediction: HAM (not spam)")
        st.metric("Model confidence", f"{confidence:.1%}")
        st.caption("Confidence is an estimated probability, not a guarantee.")
