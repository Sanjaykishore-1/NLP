import pathlib as path

import pandas as pd
import joblib
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split

project_root = path(__file__).resolve().parents[2]

df = pd.read_csv(project_root/"data"/"processed"/"cleaned_email_spam.csv")
df["clean_email"] = df["clean_email"].fillna("")

model = joblib.load(project_root/"models"/"spam_model.pkl")

vectorizer = joblib.load(project_root/"models"/"vectorizer.pkl")

X = vectorizer.transform("df["clean_email"]")
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size= 0.2, random_state = 32, shuffle= True)

train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)

labels = ["spam", "Ham"]

print("training Evaluvation: ", classification_report(y_train,train_prediction)
      confusion_matrix(y_train,train_prediction, labels = labels))

print("test Evaluvation: ", classification_report(y_test,test_prediction)
      confusion_matrix(y_test,test_prediction, labels = labels))