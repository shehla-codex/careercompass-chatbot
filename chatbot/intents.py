"""
chatbot/intents.py
------------------
Intent recognition, explanation, and evaluation module for CareerCompass.

Uses a scikit-learn pipeline combining word n-grams and character n-grams
(``TfidfVectorizer`` via ``FeatureUnion``) with ``LogisticRegression`` on top
of the bilingual English/Roman Urdu preprocessing pipeline in ``chatbot/nlp.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion

from chatbot.nlp import build_vocabulary, correct_typos, normalize_roman_urdu, preprocess

_BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_INTENTS_PATH = _BASE_DIR / "data" / "intents.json"
_DEFAULT_RESULTS_PATH = _BASE_DIR / "tests" / "intent_results.md"


def preprocess_for_intent(text: str) -> str:
    """Run the full chatbot/nlp.py text normalization pipeline for intent classification.

    Converts raw English, Roman Urdu, or mixed input into a space-joined string
    of cleaned, Roman-Urdu-normalized, typo-corrected tokens.
    """
    clean_tokens = preprocess(text)
    normalized_tokens = normalize_roman_urdu(clean_tokens)
    vocabulary = build_vocabulary()
    corrected_tokens = correct_typos(normalized_tokens, vocabulary)
    return " ".join(corrected_tokens)


def load_intents_dataset(intents_path: str | Path = _DEFAULT_INTENTS_PATH) -> list[dict[str, Any]]:
    """Load the intents JSON file and return the list of intent definitions."""
    path = Path(intents_path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return list(data.get("intents", []))


def build_features() -> FeatureUnion:
    """Word n-grams (keywords) + character n-grams (spelling variants, typos)."""
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ]
    )


def _tuned_c() -> float:
    """C found by train_model.py, or 8.0 if training has not been run."""
    try:
        return float(json.loads((_BASE_DIR / "models" / "best_params.json").read_text())["C"])
    except (OSError, ValueError, KeyError):
        return 8.0


class IntentClassifier:
    """TF-IDF (word + char_wb n-grams) + LogisticRegression intent classifier.

    Automatically trains on ``data/intents.json`` at initialization unless
    ``auto_load=True`` is passed with an existing ``model_path``.
    """

    def __init__(
        self,
        intents_path: str | Path = _DEFAULT_INTENTS_PATH,
        model_path: str | Path | None = None,
        threshold: float = 0.35,
        auto_load: bool = False,
        C: float | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")

        self.intents_path = Path(intents_path)
        self.model_path = Path(model_path) if model_path is not None else None
        self.threshold = float(threshold)
        self.C = float(C) if C is not None else _tuned_c()

        self.vectorizer: FeatureUnion | None = None
        self.classifier: LogisticRegression | None = None
        self.classes_: list[str] = []

        if auto_load and self.model_path is not None and self.model_path.exists():
            self.load(self.model_path)
        else:
            self.train(self.intents_path)

    def train(self, intents_path: str | Path | None = None) -> "IntentClassifier":
        """Train the vectorizer and classifier strictly on ``patterns`` (never ``test_phrases``)."""
        path = Path(intents_path) if intents_path is not None else self.intents_path
        intents = load_intents_dataset(path)

        texts: list[str] = []
        labels: list[str] = []
        for entry in intents:
            tag = entry["tag"]
            for pattern in entry.get("patterns", []):
                processed = preprocess_for_intent(pattern)
                if processed:
                    texts.append(processed)
                    labels.append(tag)

        if not texts:
            raise ValueError(f"No training patterns found in {path}")

        self.vectorizer = build_features()
        X_train = self.vectorizer.fit_transform(texts)

        self.classifier = LogisticRegression(
            C=self.C,
            max_iter=1000,
            random_state=42,
        )
        self.classifier.fit(X_train, labels)
        self.classes_ = list(self.classifier.classes_)
        return self

    def predict(self, text: str, threshold: float | None = None) -> dict[str, Any]:
        """Predict the user's intent with confidence and top-3 candidates.

        If preprocessed text is empty, has zero overlapping features, or its
        top probability is below ``threshold`` (default ``self.threshold`` = 0.35),
        the returned ``intent`` is ``"unknown"``.
        """
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("IntentClassifier has not been trained or loaded yet.")

        effective_threshold = self.threshold if threshold is None else float(threshold)
        processed = preprocess_for_intent(text)
        if not processed:
            return {"intent": "unknown", "confidence": 0.0, "top_3": []}

        X = self.vectorizer.transform([processed])
        if X.nnz == 0:
            return {"intent": "unknown", "confidence": 0.0, "top_3": []}

        probs = self.classifier.predict_proba(X)[0]
        ranked_indices = np.argsort(probs)[::-1]

        top_3: list[tuple[str, float]] = [
            (str(self.classes_[idx]), round(float(probs[idx]), 4))
            for idx in ranked_indices[:3]
        ]

        best_intent, best_conf = top_3[0]
        final_intent = best_intent if best_conf >= effective_threshold else "unknown"

        return {
            "intent": final_intent,
            "confidence": best_conf,
            "top_3": top_3,
        }

    def explain(self, text: str, top_k: int = 6) -> dict[str, Any]:
        """Return the top words/n-grams pushing the prediction toward the chosen intent.

        Uses exact linear contributions ``tfidf_value * logistic_weight`` for the
        predicted intent class so the UI can display a "Why this answer?" breakdown.
        """
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("IntentClassifier has not been trained or loaded yet.")

        prediction = self.predict(text)
        processed = preprocess_for_intent(text)
        if not processed or not prediction["top_3"]:
            return {
                "intent": prediction["intent"],
                "raw_top_intent": "unknown",
                "confidence": prediction["confidence"],
                "preprocessed_text": processed,
                "top_features": [],
            }

        raw_top_intent = prediction["top_3"][0][0]
        class_idx = self.classes_.index(raw_top_intent)

        X = self.vectorizer.transform([processed])
        if X.nnz == 0:
            return {
                "intent": prediction["intent"],
                "raw_top_intent": raw_top_intent,
                "confidence": prediction["confidence"],
                "preprocessed_text": processed,
                "top_features": [],
            }

        feature_names = self.vectorizer.get_feature_names_out()
        coef_row = self.classifier.coef_[class_idx]
        x_row = X.tocsr()

        contributions: list[tuple[str, float]] = []
        for col_idx, val in zip(x_row.indices, x_row.data):
            contrib = float(val * coef_row[col_idx])
            if contrib > 0:
                raw_name = str(feature_names[col_idx])
                if raw_name.startswith("word__"):
                    clean_name = raw_name.removeprefix("word__")
                elif raw_name.startswith("char__"):
                    clean_name = f"char:{raw_name.removeprefix('char__').strip()}"
                else:
                    clean_name = raw_name
                contributions.append((clean_name, round(contrib, 4)))

        contributions.sort(key=lambda item: item[1], reverse=True)
        return {
            "intent": prediction["intent"],
            "raw_top_intent": raw_top_intent,
            "confidence": prediction["confidence"],
            "preprocessed_text": processed,
            "top_features": contributions[:top_k],
        }

    def save(self, path: str | Path) -> Path:
        """Persist the trained vectorizer, classifier, and metadata using joblib."""
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Cannot save an untrained IntentClassifier.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "classes_": self.classes_,
            "threshold": self.threshold,
        }
        joblib.dump(payload, target)
        return target

    def load(self, path: str | Path) -> "IntentClassifier":
        """Load a previously saved IntentClassifier from a joblib file."""
        payload = joblib.load(Path(path))
        self.vectorizer = payload["vectorizer"]
        self.classifier = payload["classifier"]
        self.classes_ = list(payload["classes_"])
        self.threshold = float(payload.get("threshold", self.threshold))
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "IntentClassifier":
        """Convenience constructor to instantiate an IntentClassifier directly from disk."""
        return cls(model_path=path, auto_load=True)


def evaluate(
    classifier: IntentClassifier | None = None,
    intents_path: str | Path = _DEFAULT_INTENTS_PATH,
    output_path: str | Path = _DEFAULT_RESULTS_PATH,
) -> dict[str, Any]:
    """Evaluate the classifier on held-out ``test_phrases`` and save a Markdown report.

    ``test_phrases`` are never included in training. Computes overall accuracy,
    per-intent precision/recall/F1, and the confusion matrix, writing results to
    ``tests/intent_results.md``.
    """
    intents_file = Path(intents_path)
    clf = classifier if classifier is not None else IntentClassifier(intents_path=intents_file)
    intents = load_intents_dataset(intents_file)

    labels = [entry["tag"] for entry in intents]
    y_true: list[str] = []
    y_pred: list[str] = []
    misclassified: list[dict[str, Any]] = []

    for entry in intents:
        tag = entry["tag"]
        for phrase in entry.get("test_phrases", []):
            pred = clf.predict(phrase)
            predicted_tag = pred["intent"]
            y_true.append(tag)
            y_pred.append(predicted_tag)
            if predicted_tag != tag:
                misclassified.append(
                    {
                        "phrase": phrase,
                        "expected": tag,
                        "predicted": predicted_tag,
                        "confidence": pred["confidence"],
                        "top_3": pred["top_3"],
                    }
                )

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    matrix_labels = list(labels)
    if "unknown" in y_pred and "unknown" not in matrix_labels:
        matrix_labels.append("unknown")
    cm = confusion_matrix(y_true, y_pred, labels=matrix_labels)

    per_intent_rows: list[dict[str, Any]] = []
    for idx, label in enumerate(labels):
        per_intent_rows.append(
            {
                "intent": label,
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }
        )

    correct_count = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total_samples = len(y_true)

    # Build Markdown report
    lines: list[str] = [
        "# CareerCompass Intent Classifier Evaluation",
        "",
        "Evaluated strictly on held-out `test_phrases` from `data/intents.json` (never used during training).",
        "",
        "## Summary",
        "",
        f"- **Total Held-Out Test Phrases:** {total_samples}",
        f"- **Correct Predictions:** {correct_count}",
        f"- **Overall Accuracy:** {accuracy:.2%} ({accuracy:.4f})",
        f"- **Confidence Threshold:** {clf.threshold}",
        "",
        "## Per-Intent Precision & Recall",
        "",
        "| Intent | Precision | Recall | F1-Score | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in per_intent_rows:
        lines.append(
            f"| `{row['intent']}` | {row['precision']:.2f} | {row['recall']:.2f} | {row['f1']:.2f} | {row['support']} |"
        )

    lines.extend(
        [
            "",
            "## Confusion Matrix",
            "",
            "Rows = Actual Intent, Columns = Predicted Intent",
            "",
            "| Actual \\ Predicted | " + " | ".join(f"`{lbl}`" for lbl in matrix_labels) + " |",
            "| --- | " + " | ".join("---:" for _ in matrix_labels) + " |",
        ]
    )
    for row_idx, actual_label in enumerate(matrix_labels):
        row_vals = " | ".join(str(int(v)) for v in cm[row_idx])
        lines.append(f"| `{actual_label}` | {row_vals} |")

    lines.extend(["", "## Misclassified Held-Out Phrases", ""])
    if not misclassified:
        lines.append("None — all held-out test phrases were classified accurately.")
    else:
        for item in misclassified:
            lines.append(
                f"- **Phrase:** `{item['phrase']}` | **Expected:** `{item['expected']}` | "
                f"**Predicted:** `{item['predicted']}` (conf: {item['confidence']:.2f}, top_3: {item['top_3']})"
            )

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "accuracy": accuracy,
        "total_samples": total_samples,
        "correct_count": correct_count,
        "per_intent": per_intent_rows,
        "confusion_matrix": cm.tolist(),
        "labels": matrix_labels,
        "misclassified": misclassified,
        "report_path": str(report_path),
    }
