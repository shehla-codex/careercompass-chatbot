"""
tests/test_conversation.py
--------------------------
Pytest suite for CareerCompass's memory, skill matcher/comparator, and
multi-turn ConversationManager in ``chatbot/memory.py``, ``chatbot/matcher.py``,
and ``chatbot/conversation.py``.
"""

import pytest

from chatbot.conversation import ConversationManager
from chatbot.matcher import compare_careers, extract_skills, get_career_by_id, skill_gap
from chatbot.memory import ConversationMemory


@pytest.fixture(scope="module")
def shared_classifier():
    from chatbot.intents import IntentClassifier

    return IntentClassifier()


@pytest.fixture
def manager(shared_classifier) -> ConversationManager:
    return ConversationManager(classifier=shared_classifier, memory=ConversationMemory())


def test_memory_keeps_only_last_10_messages():
    mem = ConversationMemory()
    for i in range(15):
        mem.add_message("user", f"message {i}")
    assert len(mem.history) == 10
    assert mem.history[0]["text"] == "message 5"
    assert mem.history[-1]["text"] == "message 14"


def test_memory_summary_and_reset():
    mem = ConversationMemory()
    mem.update_context(
        career_id="software-engineer",
        field="Computer Science/IT/AI",
        intent="career_info",
    )
    mem.add_skills(["Python", "SQL", "Python"])
    mem.add_interests(["coding"])
    mem.quiz_answers["q1"] = "technology"
    mem.add_message("user", "Tell me about software engineer")

    snap = mem.summary()
    assert snap["last_career_id"] == "software-engineer"
    assert snap["last_field"] == "Computer Science/IT/AI"
    assert snap["last_intent"] == "career_info"
    assert snap["user_skills"] == ["Python", "SQL"]
    assert snap["user_interests"] == ["coding"]
    assert snap["quiz_answers"] == {"q1": "technology"}
    assert snap["message_count"] == 1

    mem.reset()
    snap_after = mem.summary()
    assert snap_after["last_career_id"] is None
    assert snap_after["last_field"] is None
    assert snap_after["last_intent"] is None
    assert snap_after["user_skills"] == []
    assert snap_after["message_count"] == 0


def test_extract_skills_detects_exact_and_fuzzy_skills():
    career = get_career_by_id("software-engineer")
    assert career is not None
    found = extract_skills("I know pythn, SQL, and Git version control", career)
    assert "Python / Java / JavaScript" in found
    assert "SQL & Databases" in found
    assert "Git & Version Control" in found


def test_skill_gap_returns_have_missing_and_percentage():
    gap = skill_gap(["Python", "SQL"], "software-engineer")
    assert gap["career_id"] == "software-engineer"
    assert "Python / Java / JavaScript" in gap["skills_have"]
    assert "SQL & Databases" in gap["skills_have"]
    assert len(gap["skills_missing"]) == 6
    assert gap["match_percentage"] == 25.0


def test_compare_careers_returns_complete_side_by_side_dict():
    comp = compare_careers("software-engineer", "data-scientist")
    assert comp["career_a"]["id"] == "software-engineer"
    assert comp["career_b"]["id"] == "data-scientist"
    for key in (
        "pakistan_scope",
        "abroad_scope",
        "salary_range_pkr",
        "required_skills",
        "certifications_and_exams",
        "freelancing_options",
    ):
        assert key in comp
        assert "a" in comp[key] and "b" in comp[key]


def test_compare_careers_invalid_id_raises():
    with pytest.raises(ValueError):
        compare_careers("software-engineer", "non-existent-career")


def test_followup_questions_use_remembered_career(manager: ConversationManager):
    t1 = manager.respond("Tell me about Software Engineer")
    assert t1["detected_career"] == "software-engineer"
    assert t1["intent"] == "career_info"
    assert "explanation" in t1

    t2 = manager.respond("aur salary kitni hai?")
    assert t2["intent"] == "salary"
    assert t2["detected_career"] == "software-engineer"
    assert "PKR" in t2["reply"]
    assert "verify" in t2["reply"].lower()

    t3 = manager.respond("what about abroad?")
    assert t3["intent"] == "abroad_scope"
    assert t3["detected_career"] == "software-engineer"
    assert "abroad" in t3["reply"].lower() or "north america" in t3["reply"].lower()

    t4 = manager.respond("uska roadmap batao")
    assert t4["intent"] == "roadmap"
    assert t4["detected_career"] == "software-engineer"
    assert "1." in t4["reply"]


def test_field_only_mention_lists_careers_and_asks_which_one(manager: ConversationManager):
    res = manager.respond("Tell me about civil engineering")
    assert res["detected_career"] is None
    assert res["detected_field"] == "Civil Engineering"
    assert "Structural Engineer" in res["reply"]
    assert "Which one" in res["reply"]


def test_bare_career_name_with_low_intent_falls_back_to_career_info(manager: ConversationManager):
    res = manager.respond("pharmacist")
    assert res["detected_career"] == "pharmacist-pharmd"
    assert res["intent"] == "career_info"
    assert "Pharmacist" in res["reply"]


def test_unknown_gibberish_triggers_smart_fallback(manager: ConversationManager):
    res = manager.respond("asdfghjkl qwerty zxcvbn")
    assert res["intent"] == "unknown"
    assert "didn't quite understand" in res["reply"].lower()
    assert "did you mean" in res["reply"].lower()


def test_typos_in_roman_urdu_query(manager: ConversationManager):
    res = manager.respond("docter ki salry kitni hai")
    assert res["intent"] == "salary"
    assert res["detected_career"] == "medical-doctor-mbbs"
    assert "Medical Doctor" in res["reply"]
    assert "approximate" in res["reply"].lower()


def test_roman_urdu_adds_short_closing_line(manager: ConversationManager):
    res = manager.respond("mujhe doctor banna hai roadmap batao")
    assert res["intent"] == "roadmap"
    assert res["detected_career"] == "medical-doctor-mbbs"
    assert "Mazeed maloomat chahiye" in res["reply"]


def test_english_reply_does_not_append_roman_urdu_closing(manager: ConversationManager):
    res = manager.respond("What is the freelancing scope for UI/UX Designer?")
    assert res["intent"] == "freelancing"
    assert "Mazeed maloomat" not in res["reply"]


def test_skill_gap_conversation_turn(manager: ConversationManager):
    manager.respond("Tell me about Data Scientist")
    res = manager.respond("I know Python and SQL, what skills am I missing?")
    assert res["intent"] == "skill_gap"
    assert res["detected_career"] == "data-scientist"
    assert "Match:" in res["reply"]
    assert "Skills to learn next:" in res["reply"]


def test_compare_careers_turn_and_disclaimer(manager: ConversationManager):
    res = manager.respond("Compare Software Engineer and Data Scientist")
    assert res["intent"] == "compare_careers"
    assert "Software Engineer" in res["reply"]
    assert "Data Scientist" in res["reply"]
    assert "verify" in res["reply"].lower()


def test_higher_study_includes_disclaimer(manager: ConversationManager):
    manager.respond("Tell me about AI Engineer")
    res = manager.respond("scholarship kaise milti hai")
    assert res["intent"] == "higher_study"
    assert "Fulbright" in res["reply"]
    assert "approximate" in res["reply"].lower()


def test_list_fields_and_help_and_greeting_and_thanks(manager: ConversationManager):
    g = manager.respond("Assalam o Alaikum")
    assert g["intent"] == "greeting"
    assert g["should_exit"] is False

    lf = manager.respond("Show all 10 career fields")
    assert lf["intent"] == "list_fields"
    assert "Computer Science/IT/AI" in lf["reply"]
    assert "Psychology & Education" in lf["reply"]

    hp = manager.respond("What can you do? Help me")
    assert hp["intent"] == "help"

    th = manager.respond("bohot shukriya")
    assert th["intent"] == "thanks"


@pytest.mark.parametrize("exit_phrase", ["bye", "exit", "quit", "allah hafiz"])
def test_exit_commands_end_chat(manager: ConversationManager, exit_phrase: str):
    res = manager.respond(exit_phrase)
    assert res["intent"] == "goodbye"
    assert res["should_exit"] is True


def test_empty_input_handled_gracefully(manager: ConversationManager):
    res = manager.respond("   ")
    assert res["intent"] == "unknown"
    assert res["should_exit"] is False
    assert "didn't quite understand" in res["reply"].lower()


def test_context_switch_updates_remembered_career(manager: ConversationManager):
    t1 = manager.respond("Tell me about Software Engineer")
    assert t1["detected_career"] == "software-engineer"

    t2 = manager.respond("tell me about doctor")
    assert t2["detected_career"] == "medical-doctor-mbbs"
    assert t2["intent"] == "career_info"

    t3 = manager.respond("salary?")
    assert t3["intent"] == "salary"
    assert t3["detected_career"] == "medical-doctor-mbbs"
    assert "Medical Doctor" in t3["reply"]


def test_salary_as_first_message_with_no_memory_asks_which_career(manager: ConversationManager):
    res = manager.respond("salary kitni hai?")
    assert res["intent"] == "salary"
    assert res["detected_career"] is None
    assert "which career" in res["reply"].lower()


def test_field_then_specific_career_selection(manager: ConversationManager):
    t1 = manager.respond("tell me about civil engineering")
    assert t1["detected_field"] == "Civil Engineering"
    assert t1["detected_career"] is None

    t2 = manager.respond("structural engineer")
    assert t2["detected_career"] == "structural-engineer"
    assert t2["intent"] == "career_info"
    assert "Structural Engineer" in t2["reply"]


def test_mixed_roman_urdu_skill_gap_message(manager: ConversationManager):
    res = manager.respond("mujhe python aati hai, data scientist banne ke liye aur kya seekhun?")
    assert res["intent"] == "skill_gap"
    assert res["detected_career"] == "data-scientist"
    assert "Python / R Programming" in res["reply"]
    assert "Match:" in res["reply"]
    assert "Skills to learn next:" in res["reply"]
