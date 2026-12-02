import re

import joblib
from src.data.preprocess import clean_batch

model = joblib.load("models/spam_model.pkl")

vectorizer = joblib.load("models/vectorizer.pkl")


def normalize(text):
    # Same steps as process_dataset.py, so predictions see the same text as training.
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text


while True:
    email = input("\nEnter Email: ")

    # clean_batch takes a list and returns a list, so pass a one-item list and take the single result.
    X = vectorizer.transform(clean_batch([normalize(email)]))

    prediction = model.predict(X)

    print("\nPrediction:", prediction[0])