"""Reproducible baseline; keeps the historical notebook unchanged."""
import argparse
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def train(data):
    required = {"text", "label"}
    if not required.issubset(data.columns):
        raise ValueError("CSV must include text and label columns")
    data = data.dropna(subset=["text", "label"])
    if set(data.label.unique()) != {"FAKE", "REAL"}:
        raise ValueError("Expected exactly FAKE and REAL labels")
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, data.label, test_size=0.2, random_state=7, stratify=data.label
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)),
        ("classifier", SGDClassifier(loss="hinge", random_state=7, max_iter=1000)),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return {"train_rows": len(x_train), "test_rows": len(x_test),
            "accuracy": accuracy_score(y_test, predictions),
            "labels": ["FAKE", "REAL"],
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=["FAKE", "REAL"]).tolist()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Path to an authorized news CSV")
    args = parser.parse_args()
    print(json.dumps(train(pd.read_csv(args.csv)), indent=2))
