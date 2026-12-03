"""
tests/test_interview.py
-----------------------
Pytest suite for the mock interview and its deterministic scoring in ``chatbot/interview.py``.
"""

from chatbot.interview import (
    MockInterview,
    keyword_hit,
    load_interview_data,
    score_answer,
)

STRONG = (
    "Supervised machine learning trains a model on labelled data. For example emails are labels "
    "spam or not spam, then the model can predict new emails and we check accuracy on a test set."
)
WEAK = "it is about computers"


def cs_ml_question():
    return load_interview_data()["fields"]["Computer Science/IT/AI"][3]


def test_question_bank_has_4_questions_for_each_of_10_fields_and_5_general():
    data = load_interview_data()
    assert len(data["general"]) == 5
    assert len(data["fields"]) == 10
    for field, questions in data["fields"].items():
        assert len(questions) == 4, field
        for q in questions + data["general"]:
            assert len(q["expected_keywords"]) >= 5
            assert q["hint"] and q["question"]


def test_strong_answer_scores_high():
    result = score_answer(STRONG, cs_ml_question())
    assert result["score"] >= 8.0
    assert "model" in result["matched"]


def test_weak_answer_scores_low():
    assert score_answer(WEAK, cs_ml_question())["score"] <= 2.0


def test_empty_answer_scores_zero():
    for text in ("", "   ", "!!! ???"):
        result = score_answer(text, cs_ml_question())
        assert result["score"] == 0.0
        assert result["matched"] == []


def test_strong_beats_medium_beats_weak_and_empty():
    q = cs_ml_question()
    medium = "Supervised learning uses a model trained on data to predict things."
    strong_score = score_answer(STRONG, q)["score"]
    medium_score = score_answer(medium, q)["score"]
    weak_score = score_answer(WEAK, q)["score"]
    empty_score = score_answer("", q)["score"]
    assert strong_score > medium_score > weak_score >= empty_score


def test_scores_stay_between_0_and_10():
    q = cs_ml_question()
    for text in (STRONG, WEAK, STRONG * 5, "model " * 50):
        assert 0.0 <= score_answer(text, q)["score"] <= 10.0


def test_repeated_word_spam_gets_no_length_points_and_a_low_score():
    result = score_answer("model " * 12, cs_ml_question())
    assert result["length_points"] == 0.0
    assert result["score"] < 3.0


def test_scoring_is_deterministic():
    q = cs_ml_question()
    assert score_answer(STRONG, q) == score_answer(STRONG, q)


def test_misspelled_keywords_still_match():
    typo = "supervised lerning uses labls and trainning data to predict with a model and measure acuracy"
    matched = score_answer(typo, cs_ml_question())["matched"]
    for keyword in ("training", "labels", "accuracy"):
        assert keyword in matched


def test_word_stems_match_but_short_acronyms_need_an_exact_match():
    assert keyword_hit("listen", ["listening"]) is True
    assert keyword_hit("plc", ["plc"]) is True
    assert keyword_hit("plc", ["plcs"]) is False


def test_start_with_a_field_uses_one_hr_question_plus_four_field_questions():
    interview = MockInterview()
    reply = interview.start("Law")
    assert len(interview.questions) == 5
    assert interview.questions[0]["id"] == "hr-1"
    assert all(q["id"].startswith("lw-") for q in interview.questions[1:])
    assert "Question 1/5" in reply and "Law" in reply


def test_start_without_a_field_uses_five_general_questions():
    interview = MockInterview()
    reply = interview.start(None)
    assert [q["id"] for q in interview.questions] == ["hr-1", "hr-2", "hr-3", "hr-4", "hr-5"]
    assert "general HR" in reply
    interview.start("Not A Field")
    assert len(interview.questions) == 5 and interview.field is None


def test_full_interview_reports_an_average_and_finishes():
    interview = MockInterview()
    interview.start("Computer Science/IT/AI")
    outcome = None
    for _ in range(5):
        outcome = interview.answer("I am a student with a degree and a project and my goal is experience in software skills.")
    assert outcome["done"] is True
    assert interview.active is False
    assert "Interview complete" in outcome["reply"]
    expected = round(sum(r["score"] for r in interview.results) / 5, 1)
    assert outcome["average"] == expected


def test_skip_does_not_count_as_an_answer():
    interview = MockInterview()
    interview.start("Law")
    outcome = interview.answer("skip")
    assert interview.skipped == 1
    assert interview.results == []
    assert interview.index == 1
    assert outcome["score"] is None
    assert "Question 2/5" in outcome["reply"]


def test_stop_ends_the_interview_with_a_partial_summary():
    interview = MockInterview()
    interview.start("Law")
    interview.answer("A contract needs offer, acceptance, consideration and consent from both parties.")
    outcome = interview.answer("stop")
    assert outcome["stopped"] is True
    assert interview.active is False
    assert "Interview so far" in outcome["reply"]


def test_stop_before_answering_gives_no_score():
    interview = MockInterview()
    interview.start("Law")
    outcome = interview.answer("stop")
    assert outcome["stopped"] is True
    assert outcome["average"] is None
    assert "score" not in outcome["reply"].lower() or "no score" in outcome["reply"].lower()


def test_low_scores_show_a_model_answer_hint_and_high_scores_do_not():
    q = cs_ml_question()
    from chatbot.interview import build_feedback

    weak_feedback = build_feedback(score_answer(WEAK, q), q)
    strong_feedback = build_feedback(score_answer(STRONG, q), q)
    assert "Model answer hint" in weak_feedback
    assert "Model answer hint" not in strong_feedback
    assert "Tip:" in weak_feedback and "Tip:" in strong_feedback
