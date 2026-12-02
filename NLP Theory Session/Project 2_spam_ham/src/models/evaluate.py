from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_email_spam.csv")
df["clean_email"] = df["clean_email"].fillna("")

model = joblib.load(PROJECT_ROOT / "models" / "spam_model.pkl")
vectorizer = joblib.load(PROJECT_ROOT / "models" / "vectorizer.pkl")

X = vectorizer.transform(df["clean_email"])
y = df["label"]

# Same split as train.py, so the test set was never used for training.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=43, test_size=0.2, stratify=y
)

labels = ["ham", "spam"]

train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)

print("Training evaluation:")
print(classification_report(y_train, train_prediction))
print(confusion_matrix(y_train, train_prediction, labels=labels))

print("Test evaluation:")
print(classification_report(y_test, test_prediction))
print(confusion_matrix(y_test, test_prediction, labels=labels))
