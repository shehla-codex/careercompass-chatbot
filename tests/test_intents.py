"""
tests/test_intents.py
---------------------
Pytest suite for CareerCompass's intent classifier, explanation, and
held-out evaluation in ``chatbot/intents.py`` and ``data/intents.json``.
"""

import json
from pathlib import Path

import pytest

from chatbot.intents import IntentClassifier, evaluate


@pytest.fixture(scope="module")
def classifier() -> IntentClassifier:
    """Shared IntentClassifier trained once on data/intents.json patterns."""
    return IntentClassifier()


def test_intents_json_structure_and_no_train_test_leakage():
    expected_intents = {
        "greeting",
        "goodbye",
        "thanks",
        "help",
        "list_fields",
        "career_info",
        "skill_gap",
        "roadmap",
        "salary",
        "certifications",
        "higher_study",
        "abroad_scope",
        "freelancing",
        "compare_careers",
        "career_quiz",
        "mock_interview",
    }
    path = Path(__file__).resolve().parent.parent / "data" / "intents.json"
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    intents = data["intents"]
    assert {entry["tag"] for entry in intents} == expected_intents

    for entry in intents:
        patterns = entry["patterns"]
        test_phrases = entry["test_phrases"]
        assert len(patterns) >= 15, f"{entry['tag']} has fewer than 15 patterns"
        assert len(test_phrases) >= 5, f"{entry['tag']} has fewer than 5 test_phrases"
        overlap = {p.strip().lower() for p in patterns} & {
            t.strip().lower() for t in test_phrases
        }
        assert not overlap, f"Train/test overlap in {entry['tag']}: {overlap}"


@pytest.mark.parametrize(
    "query,expected_intent",
    [
        ("Hello, good morning!", "greeting"),
        ("Goodbye, take care!", "goodbye"),
        ("Thank you very much for your help", "thanks"),
        ("What can you do? Help me use this", "help"),
        ("Show me all 10 career fields", "list_fields"),
        ("Tell me about a software engineer", "career_info"),
        ("What skills am I missing for data science?", "skill_gap"),
        ("How do I become a corporate lawyer?", "roadmap"),
        ("What is the salary of a doctor in Pakistan?", "salary"),
        ("Which certifications are best for cybersecurity?", "certifications"),
        ("Tell me about Fulbright scholarship for MS", "higher_study"),
        ("What is the abroad job scope for civil engineers?", "abroad_scope"),
        ("Can graphic designers do freelancing on Upwork?", "freelancing"),
        ("Compare software engineer and data scientist", "compare_careers"),
        ("Start the career match quiz", "career_quiz"),
        ("Start a mock interview for software engineer", "mock_interview"),
    ],
)
def test_predict_english_intents(classifier: IntentClassifier, query: str, expected_intent: str):
    result = classifier.predict(query)
    assert result["intent"] == expected_intent
    assert result["confidence"] >= classifier.threshold
    assert len(result["top_3"]) == 3


@pytest.mark.parametrize(
    "query,expected_intent",
    [
        ("assalam o alaikum", "greeting"),
        ("khuda hafiz phir milenge", "goodbye"),
        ("bohot shukriya", "thanks"),
        ("software engineer ki tankhwah kitni hai", "salary"),
        ("mujhe doctor banna hai roadmap batao", "roadmap"),
        ("scholarship kaise milti hai", "higher_study"),
        ("bahir jane ka scope kya hai", "abroad_scope"),
        ("ca vs acca konsa behtar hai", "compare_careers"),
        ("mujhe interview ki taiyari karwao", "mock_interview"),
        ("mujhe pata nahi konsi field choose karun test lo", "career_quiz"),
    ],
)
def test_predict_roman_urdu_and_mixed_intents(
    classifier: IntentClassifier, query: str, expected_intent: str
):
    result = classifier.predict(query)
    assert result["intent"] == expected_intent
    assert result["confidence"] >= classifier.threshold


@pytest.mark.parametrize(
    "query,expected_intent",
    [
        ("docter ki salry kitni hai", "salary"),
        ("scholrship kaise milegi", "higher_study"),
        ("mock intreview shuru karo", "mock_interview"),
        ("freelancng options batao", "freelancing"),
    ],
)
def test_predict_handles_typos(classifier: IntentClassifier, query: str, expected_intent: str):
    result = classifier.predict(query)
    assert result["intent"] == expected_intent


@pytest.mark.parametrize(
    "query",
    [
        "asdfghjkl qwerty zxcvbn",
        "zxqwert yuiop 12345",
        "aaj cricket match kab shuru hoga",
        "how to cook chicken biryani",
    ],
)
def test_predict_unknown_and_gibberish(classifier: IntentClassifier, query: str):
    result = classifier.predict(query)
    assert result["intent"] == "unknown"


@pytest.mark.parametrize("query", ["", "   ", "!!! ???", "hai ka ki ke"])
def test_predict_empty_and_stopword_only_returns_unknown(
    classifier: IntentClassifier, query: str
):
    result = classifier.predict(query)
    assert result["intent"] == "unknown"
    assert result["confidence"] == 0.0
    assert result["top_3"] == []


def test_predict_respects_configurable_threshold(classifier: IntentClassifier):
    strict = classifier.predict("software engineer salary in pakistan", threshold=0.9999)
    assert strict["intent"] == "unknown"
    assert strict["top_3"][0][0] == "salary"


def test_explain_returns_positive_contributing_features(classifier: IntentClassifier):
    explanation = classifier.explain("software engineer ki tankhwah kitni hai")
    assert explanation["intent"] == "salary"
    assert explanation["confidence"] >= 0.35
    assert explanation["top_features"]
    scores = [score for _, score in explanation["top_features"]]
    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_save_and_load_with_joblib(classifier: IntentClassifier, tmp_path: Path):
    model_file = tmp_path / "intent_model.joblib"
    classifier.save(model_file)
    assert model_file.exists()

    loaded = IntentClassifier.from_file(model_file)
    orig = classifier.predict("scholarship kaise milti hai")
    restored = loaded.predict("scholarship kaise milti hai")
    assert restored == orig


def test_evaluate_generates_report_and_achieves_high_accuracy(
    classifier: IntentClassifier, tmp_path: Path
):
    report_path = tmp_path / "intent_results.md"
    metrics = evaluate(classifier=classifier, output_path=report_path)
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Per-Intent Precision & Recall" in content
    assert "Confusion Matrix" in content
    assert metrics["total_samples"] >= 80
    assert metrics["accuracy"] >= 0.85
