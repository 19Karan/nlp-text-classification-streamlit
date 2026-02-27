# 🚀 NLP Text Classification Streamlit App

An end-to-end Natural Language Processing (NLP) project that performs real-time text classification (Spam Detection / Sentiment Analysis) using TF-IDF and Logistic Regression.

This project demonstrates text preprocessing, feature engineering, model training, and interactive deployment using Streamlit — without using pickle files (dynamic model training).

---

## 📌 Features

- Text cleaning (lowercasing, regex, stopword removal)
- TF-IDF feature extraction
- Logistic Regression model
- Real-time text prediction
- Upload your own dataset (TSV format)
- Clean modular project structure
- Interactive Streamlit interface

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit

---

## 📂 Project Structure

nlp-text-classification-streamlit/
│
├── README.md # Project documentation
├── requirements.txt # Project dependencies
├── .gitignore # Ignored files
│
├── data/ # Raw datasets
│ ├── amazonreviews.tsv
│ ├── smsspamcollection.tsv
│ ├── iphone.txt
│ ├── modi.txt
│ ├── positive-words.txt
│ └── negative-words.txt
│
├── notebooks/ # Experimental notebooks
│ ├── feature_ext_classwork.ipynb
│ ├── MyMovieSenti.ipynb
│ └── Spacy-Basics.ipynb
│
├── src/ # Application source code
│ └── app.py # Main Streamlit application
