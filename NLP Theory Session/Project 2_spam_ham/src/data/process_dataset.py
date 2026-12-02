from pathlib import Path
import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm")
BASE_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "email_spam.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_PATH = PROCESSED_DIR / "cleaned_email_spam.csv"


def clean_batch(texts):
    cleaned = []
    docs = nlp.pipe(texts, disable=["parser", "ner"], batch_size=200)
    for doc in docs:
        words = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
        cleaned.append(" ".join(words))
    return cleaned


def process_dataset():
    print("Processing the dataset...")

    df = pd.read_csv(RAW_PATH, encoding="latin-1")
    # The raw file has v1 (label), v2 (email text), and three empty unnamed columns.
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    print("Dataset Loaded successfully!")

    texts = df["text"].astype(str).str.lower()
    texts = texts.str.replace(r"http\S+|www\S+|https\S+", "", regex=True)
    texts = texts.str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)

    print("Preprocessing the text data...")
    df["clean_email"] = clean_batch(texts.tolist())
    print("Text data preprocessing completed!")

    # to_csv fails if the folder doesn't exist, so create it first.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Processed dataset saved to '{PROCESSED_PATH}'.")

    return df


if __name__ == "__main__":
    process_dataset()