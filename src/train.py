"""Train several models, compare them, and save the best one (by F1)."""
from pathlib import Path

from sklearn.calibration import CalibratedClassifierCV
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "spam.csv"
MODEL_PATH = ROOT / "models" / "spam_model.joblib"


def build(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])


def main():
    df = pd.read_csv(DATA).dropna()
    df["y"] = (df["label"].str.lower() == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["y"], test_size=0.2, stratify=df["y"], random_state=42)

    candidates = {
        "naive_bayes": MultinomialNB(alpha=0.1),
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "linear_svm": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=5),
    }

    best_name, best_model, best_f1 = None, None, -1
    for name, clf in candidates.items():
        model = build(clf).fit(X_train, y_train)
        preds = model.predict(X_test)
        f1 = f1_score(y_test, preds)
        print(f"\n=== {name} (F1={f1:.4f}) ===")
        print(classification_report(y_test, preds, target_names=["ham", "spam"]))
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    print(f"\nBest model: {best_name} (F1={best_f1:.4f})")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"Saved to {MODEL_PATH}")

    ConfusionMatrixDisplay.from_estimator(
        best_model, X_test, y_test, display_labels=["ham", "spam"])
    plt.title(f"Confusion matrix: {best_name}")
    plt.savefig(ROOT / "models" / "confusion_matrix.png", dpi=120)


if __name__ == "__main__":
    main()
