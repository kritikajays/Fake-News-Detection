import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

a = pd.read_csv("DataSet/Fake.csv").assign(label="FAKE")
b = pd.read_csv("DataSet/True.csv").assign(label="REAL")
df = pd.concat([a, b])[["title", "text", "label"]].dropna()
# Reuters tag hatao, warna model sirf isi se REAL pehchan lega
df["text"] = df["text"].str.replace(r"^.{0,100}?\(Reuters\)\s*-?", "", regex=True)
df["content"] = df["title"] + " " + df["text"]
df = df.drop_duplicates("content")
print("Total articles:", len(df))
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, max_features=30000)
model = LogisticRegression(max_iter=1000).fit(vectorizer.fit_transform(X_train), y_train)
print("Accuracy:", round(model.score(vectorizer.transform(X_test), y_test) * 100, 2))
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
