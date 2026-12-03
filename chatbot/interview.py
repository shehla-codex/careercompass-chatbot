"""
chatbot/interview.py
--------------------
Mock interview practice for CareerCompass.

Scoring idea (0-10 per answer, fully deterministic):
    * 7 points  -> KEYWORD COVERAGE: how many of the question's expected keywords the
                   student used. Matching is tolerant: exact word, same word stem
                   ("listen" ~ "listening") or a close spelling (rapidfuzz). Covering about
                   half of the expected keywords already gives the full 7 points.
    * 3 points  -> LENGTH / CLARITY: very short answers get fewer points; copy-pasted or
                   repeated words get none.

An interview has 5 questions: one general HR question followed by 4 questions from the
chosen field. If no field is known, the 5 general HR questions are used instead.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

_BASE_DIR = Path(__file__).resolve().parent.parent
_QUESTIONS_PATH = _BASE_DIR / "data" / "interview_questions.json"

_SKIP_WORDS = {"skip", "next", "pass"}
_STOP_WORDS = {"stop", "cancel", "stop interview", "quit interview", "exit interview", "end interview"}

KEYWORD_POINTS = 7.0
LENGTH_POINTS = 3.0


def load_interview_data(path: str | Path = _QUESTIONS_PATH) -> dict[str, Any]:
    """Load the interview question bank (general HR questions + per-field questions)."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _word_matches(token: str, keyword: str) -> bool:
    """True if ``token`` is the keyword, shares its stem, or is a close misspelling."""
    if token == keyword:
        return True
    if len(keyword) < 4 or len(token) < 4:
        return False  # short acronyms (plc, cad, git, lms) must match exactly
    if token.startswith(keyword):
        return True  # listening ~ listen
    if keyword.startswith(token) and len(token) >= 5:
        return True  # protect ~ protection
    return fuzz.ratio(token, keyword) >= 85.0


def keyword_hit(keyword: str, tokens: list[str]) -> bool:
    """Check one expected keyword (single or multi word) against the answer tokens."""
    parts = _tokens(keyword)
    if not parts:
        return False
    return all(any(_word_matches(tok, part) for tok in tokens) for part in parts)


def score_answer(answer: str, question: dict[str, Any]) -> dict[str, Any]:
    """Score one answer from 0 to 10 and explain the result."""
    tokens = _tokens(answer)
    keywords: list[str] = list(question.get("expected_keywords", []))
    if not tokens:
        return {"score": 0.0, "matched": [], "missing": keywords, "word_count": 0,
                "keyword_points": 0.0, "length_points": 0.0}

    matched = [kw for kw in keywords if keyword_hit(kw, tokens)]
    missing = [kw for kw in keywords if kw not in matched]

    target = max(2, math.ceil(0.5 * len(keywords))) if keywords else 1
    keyword_points = KEYWORD_POINTS * min(1.0, len(matched) / target) if keywords else 0.0

    word_count = len(tokens)
    unique_ratio = len(set(tokens)) / word_count
    if word_count >= 10 and unique_ratio < 0.5:
        length_points = 0.0  # repeated words, no real explanation
    elif word_count >= 30:
        length_points = 3.0
    elif word_count >= 15:
        length_points = 2.0
    elif word_count >= 8:
        length_points = 1.0
    else:
        length_points = 0.0

    score = round(min(10.0, keyword_points + length_points), 1)
    return {"score": score, "matched": matched, "missing": missing, "word_count": word_count,
            "keyword_points": round(keyword_points, 1), "length_points": length_points}


def build_feedback(result: dict[str, Any], question: dict[str, Any]) -> str:
    """Friendly feedback: strengths, missing points and one improvement tip."""
    lines = [f"**Score: {result['score']}/10**"]
    if result["matched"]:
        lines.append("Strengths: you covered " + ", ".join(result["matched"][:4]) + ".")
    else:
        lines.append("Strengths: you attempted the question, which is a good start.")
    if result["missing"] and result["score"] < 9:
        lines.append("Missing points: try to mention " + ", ".join(result["missing"][:3]) + ".")
    if result["word_count"] < 15:
        tip = "Give 3-4 sentences and add one real example."
    elif result["keyword_points"] < KEYWORD_POINTS:
        tip = "Use more of the key terms of this topic in your explanation."
    else:
        tip = "Great depth. Add a real project or experience to stand out even more."
    lines.append("Tip: " + tip)
    if result["score"] < 7 and question.get("hint"):
        lines.append("Model answer hint: " + question["hint"])
    return "\n".join(lines)


def _rating(avg: float) -> str:
    if avg >= 8:
        return "Excellent, you are interview ready!"
    if avg >= 6:
        return "Good, a little more practice will make you confident."
    if avg >= 4:
        return "Fair, revise the key terms and practise answering aloud."
    return "Needs practice, study the model hints and try again."


class MockInterview:
    """Five-question mock interview with deterministic scoring."""

    def __init__(self, questions_path: str | Path = _QUESTIONS_PATH) -> None:
        self.data = load_interview_data(questions_path)
        self.active: bool = False
        self.field: str | None = None
        self.questions: list[dict[str, Any]] = []
        self.index: int = 0
        self.results: list[dict[str, Any]] = []
        self.skipped: int = 0

    # ------------------------------------------------------------------ flow
    def build_questions(self, field: str | None) -> list[dict[str, Any]]:
        general = list(self.data.get("general", []))
        field_questions = list(self.data.get("fields", {}).get(field or "", []))
        if field_questions:
            return general[:1] + field_questions[:4]
        return general[:5]

    def start(self, field: str | None = None) -> str:
        """Start a new interview. Unknown or missing field uses the general HR questions."""
        self.field = field if field in self.data.get("fields", {}) else None
        self.questions = self.build_questions(self.field)
        self.index = 0
        self.results = []
        self.skipped = 0
        self.active = True
        topic = f"**{self.field}**" if self.field else "general HR"
        intro = (f"Let's practise a {topic} mock interview with {len(self.questions)} questions. "
                 "Answer in your own words. You can type skip or stop anytime.")
        return intro + "\n\n" + self.format_question()

    def format_question(self) -> str:
        q = self.questions[self.index]
        return f"**Interview Question {self.index + 1}/{len(self.questions)}:** {q['question']}"

    def answer(self, user_text: str) -> dict[str, Any]:
        """Process one answer. Returns {reply, done, stopped, score, average}."""
        text = (user_text or "").strip()
        lowered = text.lower()

        if lowered in _STOP_WORDS:
            self.active = False
            summary = self.format_summary(partial=True) if self.results else ""
            reply = "Okay, I stopped the mock interview."
            if summary:
                reply += "\n\n" + summary
            return {"reply": reply, "done": False, "stopped": True, "score": None, "average": self.average()}

        question = self.questions[self.index]
        feedback = ""
        score: float | None = None
        if lowered in _SKIP_WORDS:
            self.skipped += 1
            feedback = "Skipped. Here is a model hint for next time: " + question.get("hint", "")
        else:
            result = score_answer(text, question)
            result["question"] = question["question"]
            self.results.append(result)
            score = result["score"]
            feedback = build_feedback(result, question)

        self.index += 1
        if self.index >= len(self.questions):
            self.active = False
            reply = feedback + "\n\n" + self.format_summary()
            return {"reply": reply, "done": True, "stopped": False, "score": score, "average": self.average()}
        return {"reply": feedback + "\n\n" + self.format_question(), "done": False, "stopped": False,
                "score": score, "average": self.average()}

    # ---------------------------------------------------------------- summary
    def average(self) -> float | None:
        if not self.results:
            return None
        return round(sum(r["score"] for r in self.results) / len(self.results), 1)

    def format_summary(self, partial: bool = False) -> str:
        avg = self.average()
        if avg is None:
            return "No questions were answered, so there is no score yet. Say 'mock interview' to try again."
        best = max(self.results, key=lambda r: r["score"])
        weakest = min(self.results, key=lambda r: r["score"])
        title = "Interview so far" if partial else "Interview complete"
        lines = [
            f"**{title}: average score {avg}/10** ({len(self.results)} answered, {self.skipped} skipped)",
            _rating(avg),
            f"Best answer: {best['question']} ({best['score']}/10)",
        ]
        if weakest is not best:
            lines.append(f"Needs the most work: {weakest['question']} ({weakest['score']}/10)")
        return "\n".join(lines)
