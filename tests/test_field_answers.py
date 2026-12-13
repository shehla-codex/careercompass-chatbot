"""
tests/test_field_answers.py
---------------------------
When a student names a FIELD (not one career) and asks about salary, roadmap, certifications and
so on, the chatbot answers for all careers of that field (``ConversationManager._format_field_summary``).
"""

import pytest

from chatbot.conversation import ConversationManager
from chatbot.matcher import get_all_fields, get_careers_by_field
from chatbot.memory import ConversationMemory


@pytest.fixture(scope="module")
def shared_classifier():
    from chatbot.intents import IntentClassifier

    return IntentClassifier()


@pytest.fixture
def manager(shared_classifier) -> ConversationManager:
    return ConversationManager(classifier=shared_classifier, memory=ConversationMemory())


@pytest.mark.parametrize(
    "intent",
    ["salary", "roadmap", "certifications", "higher_study", "abroad_scope", "freelancing", "skill_gap"],
)
def test_field_summary_covers_every_career_of_the_field_for_every_topic(manager: ConversationManager, intent: str):
    for field in get_all_fields():
        reply = manager._format_field_summary(intent, field)
        for career in get_careers_by_field(field):
            assert career["name"] in reply, (intent, field, career["name"])
        assert "Which one would you like to explore" in reply


def test_salary_summary_shows_pkr_ranges_and_the_disclaimer(manager: ConversationManager):
    reply = manager._format_field_summary("salary", "Law")
    assert "Approximate monthly salary" in reply
    assert reply.count("PKR") >= 2 * len(get_careers_by_field("Law"))
    assert "entry" in reply and "mid" in reply and "senior" in reply
    assert "Note:" in reply
    assert "(approx., verify)" not in reply  # kept short, the disclaimer covers it


def test_roadmap_summary_has_no_disclaimer_but_scholarships_do(manager: ConversationManager):
    assert "Note:" not in manager._format_field_summary("roadmap", "Law")
    assert "Note:" in manager._format_field_summary("higher_study", "Law")


def test_businessman_salary_question_gets_business_salaries_not_a_career_list(manager: ConversationManager):
    reply = manager.respond("i mean as a businessman how much i earn in month app?")
    assert reply["intent"] == "salary"
    assert "Business & Management" in reply["reply"]
    assert "PKR" in reply["reply"]
    assert reply["detected_career"] is None


def test_salary_follow_up_after_a_field_list_uses_the_remembered_field(manager: ConversationManager):
    manager.respond("tell me about civil engineering")
    reply = manager.respond("salary?")
    assert reply["intent"] == "salary"
    assert "Civil Engineering" in reply["reply"]
    assert "Structural Engineer" in reply["reply"]
    assert "PKR" in reply["reply"]


def test_roadmap_follow_up_after_a_field_list_uses_the_remembered_field(manager: ConversationManager):
    manager.respond("tell me about civil engineering")
    reply = manager.respond("roadmap batao")
    assert reply["intent"] == "roadmap"
    assert "Structural Engineer" in reply["reply"]


def test_a_plain_field_mention_still_lists_the_careers(manager: ConversationManager):
    reply = manager.respond("Tell me about civil engineering")
    assert "Structural Engineer" in reply["reply"]
    assert "Which one" in reply["reply"]
    assert "PKR" not in reply["reply"]


def test_after_the_field_summary_a_career_name_opens_that_career(manager: ConversationManager):
    manager.respond("tell me about civil engineering")
    manager.respond("salary?")
    reply = manager.respond("structural engineer")
    assert reply["detected_career"] == "structural-engineer"
