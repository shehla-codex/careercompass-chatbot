"""
tests/test_modes.py
-------------------
Integration tests: the quiz and the mock interview inside ConversationManager,
plus the exit-handling bug fix (a long message that contains "bye" must not end the chat).
"""

import pytest

from chatbot.conversation import ConversationManager
from chatbot.memory import ConversationMemory

TECH_QUIZ_ANSWERS = ["1", "1", "1", "1", "1", "1", "2", "python, sql, git"]


@pytest.fixture(scope="module")
def shared_classifier():
    from chatbot.intents import IntentClassifier

    return IntentClassifier()


@pytest.fixture
def manager(shared_classifier) -> ConversationManager:
    return ConversationManager(classifier=shared_classifier, memory=ConversationMemory())


def test_quiz_starts_from_a_normal_message(manager: ConversationManager):
    res = manager.respond("Start the career match quiz")
    assert res["intent"] == "career_quiz"
    assert "Question 1/" in res["reply"]
    assert manager.quiz.active is True


def test_roman_urdu_message_starts_the_quiz(manager: ConversationManager):
    res = manager.respond("mujhe pata nahi konsi field choose karun test lo")
    assert res["intent"] == "career_quiz"
    assert manager.quiz.active is True


def test_full_quiz_through_the_manager_saves_the_result_in_memory(manager: ConversationManager):
    manager.respond("Start the career match quiz")
    res = None
    for answer in TECH_QUIZ_ANSWERS:
        res = manager.respond(answer)
    assert manager.quiz.active is False
    assert "Your top career matches" in res["reply"]
    assert res["detected_career"] is not None
    assert manager.memory.last_career_id == res["detected_career"]
    assert manager.memory.quiz_answers
    assert manager.memory.last_field == "Computer Science/IT/AI"


def test_quiz_answers_are_not_treated_as_normal_questions(manager: ConversationManager):
    manager.respond("Start the career match quiz")
    res = manager.respond("1")
    assert res["intent"] == "career_quiz"
    assert "Question 2/" in res["reply"]


def test_stop_ends_the_quiz_but_the_chat_continues(manager: ConversationManager):
    manager.respond("Start the career match quiz")
    res = manager.respond("stop")
    assert manager.quiz.active is False
    assert res["should_exit"] is False
    follow_up = manager.respond("Tell me about Software Engineer")
    assert follow_up["intent"] == "career_info"
    assert follow_up["detected_career"] == "software-engineer"


def test_interview_starts_with_the_field_of_the_named_career(manager: ConversationManager):
    res = manager.respond("Start a mock interview for software engineer")
    assert res["intent"] == "mock_interview"
    assert manager.interview.active is True
    assert "Computer Science/IT/AI" in res["reply"]
    assert "Question 1/5" in res["reply"]


def test_interview_without_a_career_uses_general_questions(manager: ConversationManager):
    res = manager.respond("mujhe interview ki taiyari karwao")
    assert res["intent"] == "mock_interview"
    assert "general HR" in res["reply"]


def test_full_interview_through_the_manager(manager: ConversationManager):
    manager.respond("Start a mock interview for software engineer")
    res = None
    for _ in range(5):
        res = manager.respond("I am a student with a degree and a project and my goal is experience in software skills.")
    assert manager.interview.active is False
    assert "Interview complete" in res["reply"]
    assert res["intent"] == "mock_interview"


def test_interview_answers_are_scored_not_classified(manager: ConversationManager):
    manager.respond("Start a mock interview for software engineer")
    res = manager.respond("I am a final year student and my goal is to build software projects with experience.")
    assert "Score:" in res["reply"]
    assert "Question 2/5" in res["reply"]


@pytest.mark.parametrize("exit_phrase", ["bye", "Bye!", "exit", "quit", "allah hafiz", "Khuda Hafiz"])
def test_whole_message_exit_phrases_end_the_chat(manager: ConversationManager, exit_phrase: str):
    res = manager.respond(exit_phrase)
    assert res["intent"] == "goodbye"
    assert res["should_exit"] is True


@pytest.mark.parametrize(
    "message",
    [
        "mujhe goodbye ka matlab batao bye bye",
        "I will say bye to my friends and ask about the salary of a doctor",
        "can you explain what exit exams a law student must pass before graduation",
    ],
)
def test_long_message_containing_an_exit_word_does_not_end_the_chat(manager: ConversationManager, message: str):
    res = manager.respond(message)
    assert res["should_exit"] is False


def test_exit_phrase_ends_the_chat_even_during_the_quiz(manager: ConversationManager):
    manager.respond("Start the career match quiz")
    res = manager.respond("bye")
    assert res["should_exit"] is True
    assert manager.quiz.active is False


def test_long_interview_answer_containing_bye_is_scored_not_exit(manager: ConversationManager):
    manager.respond("Start a mock interview for software engineer")
    res = manager.respond("I will say bye bye to my fears and keep learning software skills every day.")
    assert res["should_exit"] is False
    assert res["intent"] == "mock_interview"
    assert "Score:" in res["reply"]


def test_starting_the_interview_stops_a_running_quiz(manager: ConversationManager):
    manager.respond("Start the career match quiz")
    manager.respond("stop")
    manager.respond("Start a mock interview for software engineer")
    assert manager.quiz.active is False
    assert manager.interview.active is True
