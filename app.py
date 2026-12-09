import os
import joblib
import pandas as pd
import streamlit as st

import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    """Lowercase -> remove URLs/HTML -> keep letters only -> remove stopwords -> stem."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # remove URLs
    text = re.sub(r"<.*?>", " ", text)                # remove HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)            # remove punctuation, numbers, symbols
    tokens = text.split()                             # tokenization
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]  # stopwords + very short tokens
    tokens = [stemmer.stem(t) for t in tokens]        # stemming
    return " ".join(tokens)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    return model, vectorizer

st.set_page_config(page_title="Banking Query Classifier", page_icon="🏦", layout="centered")
st.title("🏦 Banking Customer Query Classifier")
st.write("Type a customer query and the model will predict what the customer is asking about.")

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error("model.pkl or tfidf_vectorizer.pkl not found. Run the notebook first to create them.")
    st.stop()

st.caption("Categories: " + ", ".join(model.classes_))

EXAMPLES = {
    "Card arrival": "My new card has still not arrived, when will it get here?",
    "Lost or stolen card": "I lost my card yesterday and need to block it",
    "Exchange rate": "What exchange rate do you use for foreign currency?",
    "Top up failed": "My top up failed and the money is gone",
    "Cancel transfer": "Please cancel the transfer I just made",
    "Card payment fee": "Why was I charged a fee when I paid with my card?",
}

choice = st.selectbox("Try an example (optional)", ["-- write your own --"] + list(EXAMPLES))
user_text = st.text_area("Customer query", value=EXAMPLES.get(choice, ""), height=120,
                         placeholder="Type a customer query...")

if st.button("Predict category", type="primary"):
    if len(user_text.split()) < 2:
        st.warning("Please enter at least a few words.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("The text has no usable words after cleaning. Please rephrase.")
        else:
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            st.success(f"Predicted category: **{pred.upper()}**")
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                prob_df = (pd.DataFrame({"Category": model.classes_, "Confidence": probs})
                           .sort_values("Confidence", ascending=False))
                st.metric("Confidence", f"{prob_df['Confidence'].iloc[0]:.1%}")
                st.subheader("Probability for each category")
                st.bar_chart(prob_df.set_index("Category"))
                for _, r in prob_df.iterrows():
                    st.write(f"- {r['Category']}: {r['Confidence']:.1%}")

st.caption("Model trained on a subset of the BANKING77 dataset (Casanueva et al., 2020) with TF-IDF features.")
