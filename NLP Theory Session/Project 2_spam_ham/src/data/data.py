import pandas as pd

def load_data(file_path):
    return pd.read_csv(file_path, encoding="latin-1")

df = load_data("data\\raw\\email_spam.csv")

print(df.head())
print(df.columns)
print(df["label"].value_counts())