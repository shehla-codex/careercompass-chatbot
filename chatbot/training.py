"""Model training: NLP preprocessing -> TF-IDF -> compare models -> tune -> test."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from chatbot.intents import (
    IntentClassifier,
    build_features,
    load_intents_dataset,
    preprocess_for_intent,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _split(key: str) -> tuple[list[str], list[str]]:
    pairs = [(text, e["tag"]) for e in load_intents_dataset() for text in e.get(key, [])]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def run_training(save: bool = False) -> dict:
    """Train on `patterns` only; `test_phrases` are kept aside for the final test."""
    train_raw, y_train = _split("patterns")
    test_raw, y_test = _split("test_phrases")
    x_train = [preprocess_for_intent(t) for t in train_raw]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def cv(model, texts) -> float:
        pipe = Pipeline([("tfidf", build_features()), ("model", model)])
        return float(cross_val_score(pipe, texts, y_train, cv=folds).mean())

    comparison = {
        "Naive Bayes": cv(MultinomialNB(), x_train),
        "Linear SVM": cv(LinearSVC(), x_train),
        "Logistic Regression": cv(LogisticRegression(C=8.0, max_iter=2000), x_train),
    }

    # Hyperparameter tuning of the deployed model
    search = GridSearchCV(
        Pipeline([("tfidf", build_features()),
                  ("model", LogisticRegression(max_iter=2000))]),
        {"model__C": [8.0, 4.0, 16.0, 32.0, 1.0]},  # ties keep 8.0
        cv=folds,
    )
    search.fit(x_train, y_train)
    best_c = float(search.best_params_["model__C"])

    if save:
        MODELS_DIR.mkdir(exist_ok=True)
        (MODELS_DIR / "best_params.json").write_text(json.dumps({"C": best_c}))

    clf = IntentClassifier(C=best_c)
    predictions = [clf.predict(t)["intent"] for t in test_raw]
    labels = sorted(set(y_train))
    if "unknown" in predictions:
        labels.append("unknown")

    report = {
        "train_samples": len(x_train),
        "test_samples": len(test_raw),
        "intents": len(set(y_train)),
        "comparison": {k: round(v, 4) for k, v in comparison.items()},
        "cv_without_nlp": round(cv(LogisticRegression(C=best_c, max_iter=2000), train_raw), 4),
        "cv_with_nlp": round(float(search.best_score_), 4),
        "best_C": best_c,
        "test_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "test_f1": round(float(f1_score(y_test, predictions, average="macro",
                                        labels=sorted(set(y_train)))), 4),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }
    if save:
        clf.save(MODELS_DIR / "intent_model.joblib")
        (MODELS_DIR / "training_report.json").write_text(json.dumps(report, indent=2))
    return report
