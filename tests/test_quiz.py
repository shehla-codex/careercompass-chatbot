
"""
tests/test_quiz.py
------------------
Pytest suite for the career match quiz (TF-IDF + cosine similarity) in ``chatbot/quiz.py``.
All tests are deterministic (no randomness).
"""

import pytest

from chatbot.quiz import QUIZ_QUESTIONS, CareerQuiz

# One answer per question: option number, and the last one is the free-text skills answer.
TECH = ["1", "1", "1", "1", "1", "1", "2", "python, sql, git"]
LAW = ["3", "5", "5", "4", "4", "3", "1", "public speaking"]
HEALTH = ["2", "3", "2", "2", "4", "1", "1", "none"]
DESIGN = ["5", "1", "4", "3", "1", "3", "3", "photoshop, drawing"]
BUSINESS = ["4", "5", "3", "5", "3", "3", "1", "excel"]


def run_quiz(answers):
    quiz = CareerQuiz()
    quiz.start()
    outcome = None
    for answer in answers:
        outcome = quiz.answer(answer)
    return quiz, outcome


def fields_of(outcome):
    return [item["field"] for item in outcome["results"]]


def test_quiz_has_8_to_10_questions_and_a_free_text_skills_question():
    assert 8 <= len(QUIZ_QUESTIONS) <= 10
    assert QUIZ_QUESTIONS[-1]["id"] == "skills"
    assert QUIZ_QUESTIONS[-1]["options"] == []


def test_tech_lover_gets_a_computer_science_career():
    _, outcome = run_quiz(TECH)
    assert outcome["done"] is True
    assert outcome["results"][0]["field"] == "Computer Science/IT/AI"


def test_justice_lover_gets_a_law_career():
    _, outcome = run_quiz(LAW)
    assert outcome["results"][0]["field"] == "Law"


def test_science_and_helping_people_lover_gets_a_medical_career_in_top_3():
    _, outcome = run_quiz(HEALTH)
    assert "Medical & Pharmacy" in fields_of(outcome)


def test_creative_student_gets_a_design_career_in_top_3():
    _, outcome = run_quiz(DESIGN)
    assert "Media & Design" in fields_of(outcome)


def test_business_student_gets_a_finance_or_business_career_in_top_3():
    _, outcome = run_quiz(BUSINESS)
    assert {"Accounting & Finance", "Business & Management"} & set(fields_of(outcome))


def test_different_answers_give_different_top_careers():
    _, tech = run_quiz(TECH)
    _, law = run_quiz(LAW)
    assert tech["results"][0]["career_id"] != law["results"][0]["career_id"]


def test_returns_top_3_sorted_with_cosine_similarity_between_0_and_1():
    _, outcome = run_quiz(TECH)
    results = outcome["results"]
    assert len(results) == 3
    sims = [item["similarity"] for item in results]
    assert all(0.0 < s <= 1.0 for s in sims)
    assert sims == sorted(sims, reverse=True)
    for item in results:
        assert item["match_percentage"] == pytest.approx(item["similarity"] * 100, abs=0.1)


def test_profile_identical_to_a_career_document_has_similarity_close_to_1():
    quiz = CareerQuiz()
    quiz.keywords = [quiz._documents[0]]  # the first career's own interests, traits and skills
    top = quiz.rank_careers()[0]
    assert top["career_id"] == quiz._careers[0]["id"]
    assert top["similarity"] > 0.99


def test_quiz_is_deterministic():
    _, first = run_quiz(TECH)
    _, second = run_quiz(TECH)
    assert first["results"] == second["results"]


def test_letter_answer_equals_number_answer():
    quiz_a = CareerQuiz(); quiz_a.start(); quiz_a.answer("2")
    quiz_b = CareerQuiz(); quiz_b.start(); quiz_b.answer("b")
    assert quiz_a.answers == quiz_b.answers
    assert quiz_a.index == quiz_b.index == 1


def test_invalid_option_asks_again_without_moving_forward():
    quiz = CareerQuiz()
    quiz.start()
    outcome = quiz.answer("banana")
    assert quiz.index == 0
    assert "option number" in outcome["reply"].lower()
    assert outcome["done"] is False


def test_skipping_every_question_gives_no_results_and_a_helpful_message():
    quiz = CareerQuiz()
    quiz.start()
    outcome = None
    for _ in QUIZ_QUESTIONS:
        outcome = quiz.answer("skip")
    assert outcome["done"] is True
    assert outcome["results"] == []
    assert "could not find a clear match" in outcome["reply"].lower()


def test_stop_ends_the_quiz():
    quiz = CareerQuiz()
    quiz.start()
    quiz.answer("1")
    outcome = quiz.answer("stop")
    assert outcome["stopped"] is True
    assert quiz.active is False


def test_restart_clears_answers_and_returns_to_question_1():
    quiz = CareerQuiz()
    quiz.start()
    quiz.answer("2")
    quiz.answer("3")
    outcome = quiz.answer("restart")
    assert quiz.index == 0
    assert quiz.answers == {}
    assert quiz.active is True
    assert "Question 1/" in outcome["reply"]


def test_explain_match_lists_matched_interests_and_skill_gap():
    quiz, _ = run_quiz(TECH)
    why = quiz.explain_match("software-engineer")
    assert why["matched_interests"]
    assert "SQL & Databases" in why["skills_have"]
    assert "Git & Version Control" in why["skills_have"]
    assert "SQL & Databases" not in why["skills_missing"]
    assert why["skills_missing"]


def test_explain_match_unknown_career_raises():
    quiz, _ = run_quiz(TECH)
    with pytest.raises(ValueError):
        quiz.explain_match("not-a-career")


def test_final_reply_names_careers_percentages_and_reasons():
    _, outcome = run_quiz(TECH)
    reply = outcome["reply"]
    assert "Your top career matches" in reply
    assert "% match" in reply
    assert "Why:" in reply


def test_typing_the_option_in_words_selects_it():
    quiz = CareerQuiz()
    quiz.start()
    quiz.answer("computer science")
    assert quiz.index == 1
    assert quiz.answers["subjects"].startswith("Mathematics")


def test_typing_a_partial_word_selects_the_matching_option():
    quiz = CareerQuiz()
    quiz.start()
    quiz.answer("bio")
    assert quiz.answers["subjects"].startswith("Biology")


def test_typing_abroad_for_the_location_question_sets_the_preference():
    quiz = CareerQuiz()
    quiz.start()
    for answer in ["1", "1", "1", "1", "1"]:
        quiz.answer(answer)
    assert quiz.questions[quiz.index]["id"] == "location"
    quiz.answer("abroad")
    assert quiz.location_preference.startswith("Abroad")


def test_several_numbers_in_one_message_are_not_accepted():
    quiz = CareerQuiz()
    quiz.start()
    outcome = quiz.answer("1,1,1,1,1,")
    assert quiz.index == 0
    assert "ONE option number" in outcome["reply"]


def test_words_that_match_no_option_or_several_options_ask_again():
    quiz = CareerQuiz()
    quiz.start()
    quiz.answer("football")
    assert quiz.index == 0
    quiz.answer("or")  # the word "or" appears in every option label, so it is ambiguous
    assert quiz.index == 0
