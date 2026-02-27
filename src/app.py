# streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# -------------------------------
# Text Cleaning Function
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)


# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Sentiment & Spam Classifier", layout="wide")

st.title("📊 NLP Text Classification App")
st.write("Train model and predict text sentiment or spam in real-time.")

# -------------------------------
# Dataset Upload
# -------------------------------
st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader("Upload TSV File", type=["tsv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, sep="\t", header=None)

    # Detect spam dataset format
    if df.shape[1] == 2:
        df.columns = ["label", "text"]
    else:
        st.error("Dataset format not supported.")
        st.stop()

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # Clean text
    df["clean_text"] = df["text"].apply(clean_text)

    # Encode label
    df["label_encoded"] = df["label"].astype("category").cat.codes

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label_encoded"],
        test_size=0.2,
        random_state=42
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Model
    model = LogisticRegression()
    model.fit(X_train_vec, y_train)

    # Evaluation
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"Model Accuracy: {acc:.2f}")

    # -------------------------------
    # Prediction Section
    # -------------------------------
    st.write("## 🔍 Test Your Own Text")

    user_input = st.text_area("Enter text here")

    if st.button("Predict"):
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)

        label_map = dict(enumerate(df["label"].astype("category").cat.categories))
        result = label_map[prediction[0]]

        st.info(f"Prediction: {result}")

else:
    st.info("Please upload a TSV dataset (like smsspamcollection.tsv).")