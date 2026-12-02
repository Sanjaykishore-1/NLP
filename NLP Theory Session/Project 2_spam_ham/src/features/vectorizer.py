import pandas as pd
import joblib
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("data/processed/cleaned_email_spam.csv")
df["clean_email"] = df["clean_email"].fillna("")

vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2))

X = vectorizer.fit_transform(df["clean_email"])
joblib.dump(vectorizer, "models/vectorizer.pkl")

print(X.shape)