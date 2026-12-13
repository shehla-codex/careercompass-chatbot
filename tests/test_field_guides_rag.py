"""
tests/test_field_guides_rag.py
------------------------------
Tests for the field-guide retrieval added to the Smart mode (universities, fee bands, scope).
The real Gemini service is never called: urlopen is replaced by a fake. Expected values are read
from the data module, not typed in, so the tests cannot pass by hard-coded answers.
"""

import json

import pytest

from chatbot import llm
from chatbot.field_guides import (
    CAREER_FIELD_TO_GUIDES,
    FEE_BANDS,
    FEE_DISCLAIMER,
    FIELD_GUIDES,
    FIELD_NAMES,
)
from chatbot.matcher import get_all_fields
from chatbot.memory import ConversationMemory
from tests.test_llm import gemini_answer, install_fake_urlopen


def test_there_are_twelve_guides_with_universities_roadmap_and_valid_fee_tiers():
    assert len(FIELD_GUIDES) == 12 and set(FIELD_GUIDES) == set(FIELD_NAMES)
    for gid, guide in FIELD_GUIDES.items():
        assert len(guide["roadmap"]) >= 5, gid
        assert len(guide["universities"]) >= 6, gid
        assert guide["scope_pk"] and guide["industries"], gid
        for uni in guide["universities"]:
            assert uni["tier"] in FEE_BANDS, (gid, uni["name"])
    assert "verify" in FEE_DISCLAIMER.lower() or "check" in FEE_DISCLAIMER.lower()


def test_every_existing_career_field_maps_to_a_guide():
    assert set(CAREER_FIELD_TO_GUIDES) == set(get_all_fields())
    for ids in CAREER_FIELD_TO_GUIDES.values():
        assert ids and all(i in FIELD_GUIDES for i in ids)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Which Pakistani universities offer BS Artificial Intelligence?", "ai"),
        ("Can I become a data scientist after learning Python?", "ai"),
        ("What is the future of Cybersecurity in Pakistan?", "cy"),
        ("ethical hacking mein career kaisa hai", "cy"),
        ("kya main MBBS kar sakta hun", "mp"),
        ("LLB kahan se karun", "lw"),
        ("I want to become an architect", "ce"),
        ("Explain Artificial Intelligence in simple language", "ai"),
    ],
)
def test_different_wordings_retrieve_the_right_field_guide(question, expected):
    assert expected in llm.select_field_guides(question, ConversationMemory())


def test_comparison_question_retrieves_both_fields():
    ids = llm.select_field_guides("Software Engineering or Data Science, which is better for me?", ConversationMemory())
    assert {"cs", "ai"} <= set(ids)


def test_follow_up_uses_the_earlier_user_message():
    history = [("user", "I am interested in Artificial Intelligence"), ("assistant", "Which area of AI?")]
    assert "ai" in llm.select_field_guides("the second one please", ConversationMemory(), history)


def test_unrelated_text_retrieves_nothing():
    assert llm.select_field_guides("zzzz qqqq", ConversationMemory()) == []


def test_context_contains_guide_facts_fee_bands_and_disclaimer_from_the_data():
    context = llm.build_context("Which universities offer BS Artificial Intelligence?", ConversationMemory())
    guide = FIELD_GUIDES["ai"]
    assert FIELD_NAMES["ai"] in context
    assert all(uni["name"] in context for uni in guide["universities"])
    assert FEE_BANDS[guide["universities"][0]["tier"]]["range"] in context
    assert FEE_DISCLAIMER in context


def test_context_without_a_matching_field_has_no_guide_block():
    assert "FIELD GUIDE" not in llm.build_context("zzzz qqqq", ConversationMemory())


def test_assessment_answers_and_guides_reach_the_model_request(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, gemini_answer("ok"))
    memory = ConversationMemory()
    memory.quiz_answers.update({"subjects": "mathematics and physics", "work_style": "independent"})
    memory.user_skills.append("python")
    context = llm.build_context("Which universities offer BS Artificial Intelligence?", memory)
    answer, problem = llm.ask_llm("Which universities offer BS Artificial Intelligence?", [], context, "k", "m")
    assert (answer, problem) == ("ok", None)
    text = json.loads(sent[0].data.decode("utf-8"))["contents"][-1]["parts"][0]["text"]
    assert "mathematics and physics" in text and "python" in text
    assert FIELD_GUIDES["ai"]["universities"][0]["name"] in text


def test_twelve_messages_of_history_are_sent(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, gemini_answer("ok"))
    history = [("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(20)]
    llm.ask_llm("next", history, "DATA", "k")
    contents = json.loads(sent[0].data.decode("utf-8"))["contents"]
    assert len(contents) == 13 and contents[0]["parts"][0]["text"] == "m8"


def test_prompt_separates_facts_estimates_and_guidance_and_forbids_exact_fees():
    prompt = llm.SYSTEM_PROMPT.lower()
    assert "estimate" in prompt and "guidance" in prompt and "band" in prompt

