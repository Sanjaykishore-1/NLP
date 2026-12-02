from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path
from src.data.preprocess import preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]

app = FastAPI()

model = joblib.load(PROJECT_ROOT/"models"/"spam_model.pkl")

vectorizer = joblib.load(PROJECT_ROOT/"models"/"vectorizer.pkl")

class Email(BaseModel):
    text: str

@app.post("/predict")
def predict(email: Email):

    x = vectorizer.transform([preprocess_text(email.text)])

    label = model.predict(x)[0]
    return {"label": str(label)}