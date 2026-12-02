from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from src.models.build_model import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_email_spam.csv"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizer.pkl"
MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.pkl"

df = pd.read_csv(DATA_PATH)
df["clean_email"] = df["clean_email"].fillna("")

vectorizer = joblib.load(VECTORIZER_PATH)

X = vectorizer.transform(df["clean_email"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=43, test_size=0.2, stratify=y
)

model = build_model()

model.fit(X_train, y_train)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print("Training completed")