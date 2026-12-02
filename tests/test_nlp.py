"""
tests/test_nlp.py
-----------------
Pytest suite for CareerCompass's bilingual English & Roman Urdu NLP pipeline
in ``chatbot/nlp.py`` and ``data/roman_urdu_map.json``.
"""

import json
from pathlib import Path

import pytest

from chatbot.nlp import (
    build_vocabulary,
    correct_typos,
    find_career_mentions,
    normalize_roman_urdu,
    preprocess,
    process_query,
)


def test_roman_urdu_map_has_at_least_80_entries():
    map_path = Path(__file__).resolve().parent.parent / "data" / "roman_urdu_map.json"
    with map_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert isinstance(data, dict)
    assert len(data) >= 80
    assert data["naukri"] == "job"
    assert data["tankhwah"] == "salary"
    assert data["wazifa"] == "scholarship"


def test_preprocess_english_lowercases_and_removes_stopwords():
    tokens = preprocess("What is the Salary of a Software Engineer in Pakistan?")
    assert "what" in tokens
    assert "salary" in tokens
    assert "software" in tokens
    assert "engineer" in tokens
    assert "pakistan" in tokens
    for stop in ("is", "the", "of", "a", "in"):
        assert stop not in tokens


def test_preprocess_roman_urdu_removes_urdu_stopwords():
    tokens = preprocess("Mujhe software engineer banna hai aur ye bohot acha kaam hai")
    assert "mujhe" in tokens
    assert "software" in tokens
    assert "engineer" in tokens
    assert "banna" in tokens
    for stop in ("hai", "aur", "ye"):
        assert stop not in tokens


def test_preprocess_removes_punctuation_and_splits_slashes():
    tokens = preprocess("UI/UX Designer?! Salary, scope & roadmap... please!")
    assert tokens == ["ui", "ux", "designer", "salary", "scope", "roadmap"]


def test_preprocess_handles_empty_and_whitespace():
    assert preprocess("") == []
    assert preprocess("   \t\n  ") == []
    assert preprocess("!!! ??? ...") == []


def test_normalize_roman_urdu_maps_variants_to_english():
    tokens = ["mujhe", "naukri", "tankhwah", "parhai", "bahir", "wazifa", "rasta"]
    normalized = normalize_roman_urdu(tokens)
    assert normalized == [
        "me",
        "job",
        "salary",
        "study",
        "abroad",
        "scholarship",
        "roadmap",
    ]


def test_normalize_roman_urdu_expands_multiword_mappings():
    normalized = normalize_roman_urdu(["doctor", "tankha", "kitni"])
    assert normalized == ["doctor", "salary", "how", "much"]


def test_build_vocabulary_contains_careers_fields_skills_and_keywords():
    vocab = build_vocabulary()
    assert len(vocab) > 100
    for expected in ("software", "engineer", "python", "accounting", "vakeel", "pharmacist"):
        assert expected in vocab


def test_correct_typos_fixes_career_misspellings():
    vocab = build_vocabulary()
    corrected = correct_typos(["docter", "enginer", "sofware", "pharmacst"], vocab)
    assert corrected == ["doctor", "engineer", "software", "pharmacist"]


def test_correct_typos_does_not_alter_correct_words_or_unrelated_words():
    vocab = build_vocabulary()
    tokens = ["doctor", "salary", "want", "become", "chiken"]
    corrected = correct_typos(tokens, vocab)
    assert corrected == ["doctor", "salary", "want", "become", "chiken"]


def test_correct_typos_preserves_short_tokens():
    vocab = build_vocabulary()
    tokens = ["ai", "it", "hr", "ca", "me"]
    assert correct_typos(tokens, vocab) == tokens


def test_process_query_roman_urdu_software_engineer():
    result = process_query("mujhe software engineer banna hai")
    assert result["original_text"] == "mujhe software engineer banna hai"
    assert result["clean_tokens"] == ["mujhe", "software", "engineer", "banna"]
    assert result["normalized_tokens"] == ["me", "software", "engineer", "become"]
    assert result["corrected_tokens"] == ["me", "software", "engineer", "become"]
    assert result["detected_careers"]
    assert result["detected_careers"][0][0] == "software-engineer"


def test_process_query_roman_urdu_doctor_salary():
    result = process_query("doctor ki tankhwah kitni hai")
    assert result["clean_tokens"] == ["doctor", "tankhwah", "kitni"]
    assert result["normalized_tokens"] == ["doctor", "salary", "how", "much"]
    assert result["detected_careers"]
    assert result["detected_careers"][0][0] == "medical-doctor-mbbs"


def test_process_query_mixed_english_and_roman_urdu():
    result = process_query("Data scientist ka scope bahir aur sarkari jobs me kitna hai?")
    assert "scope" in result["normalized_tokens"]
    assert "abroad" in result["normalized_tokens"]
    assert "government" in result["normalized_tokens"]
    assert "job" in result["normalized_tokens"]
    assert result["detected_careers"][0][0] == "data-scientist"


def test_process_query_with_typos_still_detects_career():
    result = process_query("mujhe docter ya sofware enginer banna hai")
    assert "doctor" in result["corrected_tokens"]
    assert "software" in result["corrected_tokens"]
    assert "engineer" in result["corrected_tokens"]
    matched_ids = [cid for cid, _ in result["detected_careers"]]
    assert "medical-doctor-mbbs" in matched_ids
    assert "software-engineer" in matched_ids


def test_process_query_empty_input():
    result = process_query("")
    assert result["original_text"] == ""
    assert result["clean_tokens"] == []
    assert result["normalized_tokens"] == []
    assert result["corrected_tokens"] == []
    assert result["detected_careers"] == []
    assert result["detected_fields"] == []


@pytest.mark.parametrize(
    "query,expected_field",
    [
        ("civil", "field:Civil Engineering"),
        ("civil engineering mein scope kya hai", "field:Civil Engineering"),
        ("i like design", "field:Media & Design"),
        ("business", "field:Business & Management"),
        ("mechanical", "field:Mechanical Engineering"),
        ("electrical engineering parhai", "field:Electrical Engineering"),
    ],
)
def test_find_career_mentions_ambiguous_words_return_field_match(query, expected_field):
    mentions = find_career_mentions(query)
    assert mentions, f"Expected field match for {query!r}"
    assert mentions[0][0] == expected_field


def test_find_career_mentions_specific_disambiguates_from_field():
    mentions = find_career_mentions("what does a business analyst do?")
    assert mentions
    assert mentions[0][0] == "business-product-analyst"


def test_find_career_mentions_multiple_careers_for_comparison():
    mentions = find_career_mentions("compare software engineer and data scientist")
    ids = [cid for cid, _ in mentions]
    assert "software-engineer" in ids
    assert "data-scientist" in ids


def test_find_career_mentions_greeting_returns_empty():
    assert find_career_mentions("Assalam o Alaikum, how are you?") == []
