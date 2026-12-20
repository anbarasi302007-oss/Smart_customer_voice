"""Train, compare, tune and save the sentiment and complaint-category models.
Run from the project root:   python -m src.model_training
Optional real dataset:       python -m src.model_training --data data/raw/my_reviews.csv
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.preprocessing import clean_dataframe, derive_sentiment, load_file, weak_label_category

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                            n_jobs=-1, random_state=config.RANDOM_STATE),
}
GRIDS = {
    "Logistic Regression": {"clf__C": [0.5, 1, 2, 5]},
    "Linear SVM": {"clf__C": [0.1, 0.5, 1, 2]},
    "Naive Bayes": {"clf__alpha": [0.1, 0.5, 1.0]},
    "Random Forest": {"clf__max_depth": [None, 30]},
}
WHY = {
    "Logistic Regression": "TF-IDF creates thousands of sparse features, and a linear model can weight each word directly. "
        "It is fast, hard to overfit, and its word weights are easy to explain to business users.",
    "Linear SVM": "TF-IDF text is high-dimensional and mostly linearly separable. A linear SVM finds the widest margin "
        "between classes, which usually works very well for text.",
    "Naive Bayes": "Naive Bayes works well when word counts are strong signals and the data set is small, and it is very fast.",
    "Random Forest": "Random Forest can capture word interactions, but trees are less efficient on sparse text features.",
}


def make_pipeline(model):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
                     ("clf", clone(model))])


def evaluate(pipe, X_test, y_test, labels):
    pred = pipe.predict(X_test)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_test, pred), "precision_macro": p, "recall_macro": r, "f1_macro": f,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist()}


def compare_and_save(X, y, labels, task, path):
    """Split FIRST, fit everything (TF-IDF included) on train only, select the winner by
    cross-validation on train, and touch the test set only for the final report."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=config.RANDOM_STATE)
    print(f"\n=== {task} === train={len(X_tr)} test={len(X_te)}")
    print(y.value_counts().to_string())
    results = []
    for name, model in MODELS.items():
        t0 = time.time()
        pipe = make_pipeline(model)
        cv = cross_val_score(pipe, X_tr, y_tr, cv=3, scoring="f1_macro", n_jobs=1).mean()
        pipe.fit(X_tr, y_tr)
        m = evaluate(pipe, X_te, y_te, labels)
        m.update({"model": name, "cv_f1_macro": cv, "seconds": round(time.time() - t0, 1)})
        results.append(m)
        print(f"{name:20s} CV-F1={cv:.3f}  test acc={m['accuracy']:.3f}  test macro-F1={m['f1_macro']:.3f}")

    best_name = max(results, key=lambda r: r["cv_f1_macro"])["model"]
    print(f"Winner by cross-validated macro-F1: {best_name} -> tuning")
    grid = GridSearchCV(make_pipeline(MODELS[best_name]), GRIDS[best_name], cv=3, scoring="f1_macro", n_jobs=1)
    grid.fit(X_tr, y_tr)
    final = evaluate(grid.best_estimator_, X_te, y_te, labels)
    print(f"Tuned {best_name}: params={grid.best_params_} test macro-F1={final['f1_macro']:.3f}")

    joblib.dump({"pipeline": grid.best_estimator_, "labels": labels, "model_name": best_name}, path)
    return {"task": task, "labels": labels, "train_size": len(X_tr), "test_size": len(X_te),
            "results": results, "best_model": best_name, "best_params": {k: str(v) for k, v in grid.best_params_.items()},
            "final_test_metrics": final, "why": WHY[best_name]}


def main(data_path):
    config.MODELS_DIR.mkdir(exist_ok=True)
    raw = load_file(data_path)
    df, report = clean_dataframe(raw)          # duplicates removed BEFORE splitting
    print("Cleaning report:", report)
    df["sentiment_label"] = derive_sentiment(df)
    df = df[df["sentiment_label"].notna()]
    if df["sentiment_label"].nunique() < 2:
        raise SystemExit("Need a rating or sentiment column with at least 2 classes to train.")

    sent = compare_and_save(df["clean_text"], df["sentiment_label"], config.SENTIMENTS, "Sentiment", config.SENTIMENT_MODEL_PATH)

    neg = df[df["sentiment_label"] == "Negative"].copy()
    neg["category"] = neg["review_text"].map(weak_label_category)
    cats = [c for c in config.COMPLAINT_CATEGORIES if (neg["category"] == c).sum() >= 10]
    neg = neg[neg["category"].isin(cats)]
    comp = compare_and_save(neg["clean_text"], neg["category"], cats, "Complaint Category", config.COMPLAINT_MODEL_PATH)

    metrics = {"data_source": str(data_path), "rows_used": len(df), "cleaning_report": report,
               "is_synthetic": bool(raw.get("is_synthetic", pd.Series([False])).astype(str).str.lower().eq("true").any()),
               "sentiment": sent, "complaint": comp,
               "limitations": [
                   "Sentiment labels come from star ratings, which are noisy (people rate 3 stars but write angry text).",
                   "Complaint categories are WEAK labels created from keywords, not human annotation. The ML model learns "
                   "this keyword scheme, so its accuracy measures agreement with the keyword rules, not true human judgment.",
                   "Scores on synthetic data are optimistic because templated text is far easier than real reviews. "
                   "Train on real reviews before quoting any accuracy to a client.",
               ]}
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=float))
    print(f"\nSaved models to {config.MODELS_DIR} and metrics to {config.METRICS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.SAMPLE_FILE))
    main(ap.parse_args().data)
