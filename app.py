
import streamlit as st
import joblib
import re
import nltk
import torch
import tensorflow as tf

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

nltk.download("stopwords", quiet=True)

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Load models only once
@st.cache_resource
def load_models():

    lr_model = joblib.load("/content/model.pkl")
    vectorizer = joblib.load("/content/vectorizer.pkl")
    ann_model = tf.keras.models.load_model("/content/ann_model.keras")

    bert_path = "/content/my_bert_model"

    tokenizer = AutoTokenizer.from_pretrained(bert_path)
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        bert_path
    )

    return lr_model, vectorizer, ann_model, tokenizer, bert_model


lr_model, vectorizer, ann_model, tokenizer, bert_model = load_models()

# Text preprocessing
stop_words = set(stopwords.words("english"))
stop_words -= {"not", "no", "nor", "never"}
stemmer = PorterStemmer()

def preprocess_text(text):

    text = text.lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# Application interface
st.title("📰 Fake News Detection System")

st.write("Check whether a news article is Real or Fake.")

news = st.text_area(
    "Paste your news article here:",
    height=220,
    placeholder="Enter news article..."
)

if st.button("Check News", type="primary"):

    if not news.strip():
        st.warning("Please enter a news article.")

    else:

        with st.spinner("Analyzing news..."):

            clean_news = preprocess_text(news)

            # Logistic Regression
            lr_input = vectorizer.transform([clean_news])
            lr_pred = int(lr_model.predict(lr_input)[0])

            # ANN
            ann_input = lr_input.toarray()
            ann_probability = float(
                ann_model.predict(ann_input, verbose=0)[0][0]
            )
            ann_pred = 1 if ann_probability >= 0.5 else 0

            # DistilBERT
            inputs = tokenizer(
                news,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256
            )

            bert_model.eval()

            with torch.no_grad():
                outputs = bert_model(**inputs)

            bert_pred = int(
                torch.argmax(outputs.logits, dim=1).item()
            )

        # Display results
        results = {
            "Logistic Regression": lr_pred,
            "ANN": ann_pred,
            "DistilBERT": bert_pred
        }

        st.subheader("Prediction Results")

        for model_name, prediction in results.items():

            label = "Real News" if prediction == 1 else "Fake News"

            if prediction == 1:
                st.success(f"{model_name}: {label}")
            else:
                st.error(f"{model_name}: {label}")

        st.info(
            "These are model predictions, not independent "
            "verification of the news."
        )
