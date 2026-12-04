"""
chatbot/quiz.py
---------------
Career match quiz for CareerCompass.

How it works (the AI part):
1. Every career in ``data/careers.json`` becomes a small "document" made of its
   interests, personality traits and required skills.
2. ``TfidfVectorizer`` turns all career documents into TF-IDF vectors. Words that
   appear in only a few careers (like "justice") get a higher weight than words
   that appear in many careers (like "problem solving").
3. The student's quiz answers are converted into keywords and turned into a vector
   in the SAME vocabulary space.
4. ``cosine_similarity`` measures the angle between the student's vector and each
   career vector. 1.0 means identical direction, 0.0 means nothing in common.
5. The 3 careers with the highest cosine similarity are recommended.

Run-time state (current question, answers) is kept inside the CareerQuiz object, and
the final result is saved into ConversationMemory by the ConversationManager.
"""

from __future__ import annotations

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chatbot.matcher import extract_skills, get_career_by_id, load_careers_bundle

# Each option maps to keywords that exist in the career dataset vocabulary
# (the "interests" and "personality_traits" lists in data/careers.json).
QUIZ_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "subjects",
        "text": "Which school subject did you enjoy the most?",
        "options": [
            ("Mathematics, Computer Science or Physics", "math logic coding technology physics problem solving"),
            ("Biology or Chemistry", "biology science medicine healthcare helping people"),
            ("English, Urdu or Social Studies", "reading writing storytelling news research people"),
            ("Business, Economics or Accounting", "business numbers finance accounting marketing"),
            ("Art, Drawing or Design", "art drawing design creativity colors visuals"),
        ],
    },
    {
        "id": "work_style",
        "text": "How would you like to work every day?",
        "options": [
            ("At a desk on a computer", "coding technology data analysis"),
            ("On site, in the field or on machines", "fieldwork hardware machines buildings"),
            ("In a lab or hospital", "science research biology healthcare"),
            ("With people, talking and guiding them", "people communication teaching mentoring helping people"),
            ("In an office or court, with documents and rules", "law rules audit reading"),
        ],
    },
    {
        "id": "interest",
        "text": "Which area excites you the most?",
        "options": [
            ("Technology and building things", "technology coding building apps innovation automation"),
            ("Helping people and society", "helping people service mental health healthcare teaching"),
            ("Business and money", "business finance marketing strategy accounting"),
            ("Creativity and media", "creativity design art videos storytelling branding"),
            ("Law and justice", "law justice debating public service"),
            ("Science and research", "science research math physics environment"),
        ],
    },
    {
        "id": "personality",
        "text": "Which sentence describes you best?",
        "options": [
            ("I love analysing problems and finding logical answers", "analytical logic problem solving detail-oriented curious"),
            ("I care about people and listen well", "empathetic compassionate patient helping people listening"),
            ("I am creative and imaginative", "creative imaginative artistic inventive"),
            ("I am persuasive and a confident speaker", "persuasive confident public speaking debating articulate"),
            ("I am disciplined, ethical and careful with details", "ethical disciplined meticulous detail-oriented responsible"),
        ],
    },
    {
        "id": "teamwork",
        "text": "Which task would you enjoy the most?",
        "options": [
            ("Designing a system or a plan from scratch", "design planning engineering drawings problem solving"),
            ("Explaining a topic to others", "teaching mentoring communication public speaking"),
            ("Analysing numbers to find patterns", "numbers data statistics finance analysis"),
            ("Researching and writing a report", "research reading writing science"),
            ("Solving a real-world problem with my hands", "hardware fieldwork machines electricity"),
        ],
    },
    {
        "id": "location",
        "text": "Where do you see your career?",
        "options": [
            ("In Pakistan", ""),
            ("Abroad (Gulf, UK, Europe, North America)", ""),
            ("Both, I am open to either", ""),
        ],
    },
    {
        "id": "pressure",
        "text": "What kind of challenge do you prefer?",
        "options": [
            ("Fast-moving and high pressure", "resilient calm under stress decisive emergencies"),
            ("Steady, careful and precise", "meticulous precise methodical detail-oriented"),
            ("Open-ended, creative and experimental", "creative experimental inventive curious"),
            ("People-focused and supportive", "empathetic supportive helping people communicative"),
        ],
    },
    {
        "id": "skills",
        "text": "Finally, list the skills or tools you already know (for example: python, excel, drawing, "
        "public speaking), or type 'none'.",
        "options": [],
    },
]

_SKIP_WORDS = {"skip", "next", "pass"}
_STOP_WORDS = {"stop", "cancel", "quit quiz", "stop quiz", "exit quiz"}
_RESTART_WORDS = {"restart", "start over", "restart quiz", "again"}


def _career_document(career: dict[str, Any]) -> str:
    """Build the text 'document' of one career from interests, traits and skills."""
    parts = (
        list(career.get("interests", []))
        + list(career.get("personality_traits", []))
        + list(career.get("required_skills", []))
    )
    return " ".join(parts).lower()


def _clean_free_text(text: str) -> str:
    """Lowercase free text and map Roman Urdu words to English when the NLP module is available."""
    lowered = text.lower()
    try:  # Reuse the project's NLP pipeline for Roman Urdu support
        from chatbot.nlp import normalize_roman_urdu, preprocess

        tokens = normalize_roman_urdu(preprocess(lowered))
        return " ".join(tokens) if tokens else lowered
    except Exception:  # pragma: no cover - keeps the quiz usable without nlp.py
        return lowered


class CareerQuiz:
    """Interactive career quiz ranked with TF-IDF + cosine similarity."""

    def __init__(self) -> None:
        self.questions = QUIZ_QUESTIONS
        self.active: bool = False
        self.index: int = 0
        self.answers: dict[str, str] = {}
        self.keywords: list[str] = []
        self.free_text_skills: str = ""
        self.location_preference: str | None = None

        _, careers = load_careers_bundle()
        self._careers: list[dict[str, Any]] = list(careers)
        self._documents: list[str] = [_career_document(c) for c in self._careers]
        # sublinear_tf dampens repeated words, unigrams + bigrams catch phrases like "public speaking"
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._career_matrix = self._vectorizer.fit_transform(self._documents)

    # ------------------------------------------------------------------ flow
    def start(self) -> str:
        """Begin (or restart) the quiz and return the first question text."""
        self.active = True
        self.index = 0
        self.answers = {}
        self.keywords = []
        self.free_text_skills = ""
        self.location_preference = None
        return "Let's find your best career match! You can type skip, stop or restart anytime.\n\n" + self.format_question()

    def format_question(self) -> str:
        """Return the current question with numbered options."""
        q = self.questions[self.index]
        header = f"**Question {self.index + 1}/{len(self.questions)}:** {q['text']}"
        if not q["options"]:
            return header
        lines = [f"{i}. {label}" for i, (label, _kw) in enumerate(q["options"], start=1)]
        return header + "\n" + "\n".join(lines) + "\n(Reply with ONE option number or letter, or type it in words)"

    def _parse_option(self, text: str, n_options: int) -> int | None:
        """Convert '2', 'b' or 'option 2' to a zero-based option index."""
        cleaned = text.strip().lower().rstrip(".)")
        match = re.fullmatch(r"(?:option\s*)?(\d+)", cleaned)
        if match:
            value = int(match.group(1))
            return value - 1 if 1 <= value <= n_options else None
        if len(cleaned) == 1 and "a" <= cleaned <= "z":
            value = ord(cleaned) - ord("a")
            return value if value < n_options else None
        return None

    @staticmethod
    def _match_option_text(text: str, options: list[tuple[str, str]]) -> int | None:
        """Let students type words instead of numbers, e.g. 'computer science' or 'abroad'.

        Every word the student typed must appear in exactly ONE option label (a word also
        matches when it is the beginning of a longer label word, like 'bio' -> 'biology').
        Returns the zero-based option index, or None when nothing or several options match.
        """
        words = re.findall(r"[a-z]+", text.lower())
        if not words:
            return None
        matches: list[int] = []
        for index, (label, _kw) in enumerate(options):
            label_words = re.findall(r"[a-z]+", label.lower())
            if all(
                any(lw == w or (len(w) >= 3 and lw.startswith(w)) for lw in label_words)
                for w in words
            ):
                matches.append(index)
        return matches[0] if len(matches) == 1 else None

    def answer(self, user_text: str) -> dict[str, Any]:
        """Process one reply. Returns {reply, done, stopped, results}."""
        text = (user_text or "").strip()
        lowered = text.lower()

        if lowered in _STOP_WORDS:
            self.active = False
            return {"reply": "Okay, I stopped the career quiz. Ask me anything else about careers!",
                    "done": False, "stopped": True, "results": []}
        if lowered in _RESTART_WORDS:
            return {"reply": self.start(), "done": False, "stopped": False, "results": []}

        q = self.questions[self.index]
        skipped = lowered in _SKIP_WORDS

        if not skipped:
            if q["options"]:
                choice = self._parse_option(text, len(q["options"]))
                if choice is None:
                    choice = self._match_option_text(text, q["options"])
                if choice is None:
                    return {"reply": "Please reply with ONE option number (like 1 or 2) per message, "
                                     "or type the option in words. "
                                     "(Type 'stop' to leave the quiz.)\n\n" + self.format_question(),
                            "done": False, "stopped": False, "results": []}
                label, kw = q["options"][choice]
                self.answers[q["id"]] = label
                if q["id"] == "location":
                    self.location_preference = label
                if kw:
                    self.keywords.append(kw)
            else:  # free-text skills question
                self.answers[q["id"]] = text
                if lowered not in {"none", "no", "nothing"}:
                    self.free_text_skills = _clean_free_text(text)

        self.index += 1
        if self.index >= len(self.questions):
            self.active = False
            results = self.rank_careers()
            return {"reply": self.format_results(results), "done": True, "stopped": False, "results": results}
        return {"reply": self.format_question(), "done": False, "stopped": False, "results": []}

    # ---------------------------------------------------------------- ranking
    def user_profile_text(self) -> str:
        """All quiz answers turned into one keyword text (the 'student document')."""
        return " ".join(self.keywords + ([self.free_text_skills] if self.free_text_skills else [])).lower()

    def rank_careers(self, top_n: int = 3) -> list[dict[str, Any]]:
        """Return the top careers ranked by cosine similarity (match_percentage 0-100)."""
        profile = self.user_profile_text()
        if not profile.strip():
            return []
        user_vec = self._vectorizer.transform([profile])
        if user_vec.nnz == 0:
            return []
        scores = cosine_similarity(user_vec, self._career_matrix)[0]
        order = sorted(range(len(self._careers)), key=lambda i: (-scores[i], self._careers[i]["id"]))
        ranked: list[dict[str, Any]] = []
        for i in order[:top_n]:
            if scores[i] <= 0:
                continue
            career = self._careers[i]
            ranked.append(
                {
                    "career_id": career["id"],
                    "name": career["name"],
                    "field": career["field"],
                    "similarity": round(float(scores[i]), 4),
                    "match_percentage": round(float(scores[i]) * 100, 1),
                }
            )
        return ranked

    def explain_match(self, career_id: str) -> dict[str, Any]:
        """'Why this career?': matched interests/skills and skills still missing."""
        career = get_career_by_id(career_id)
        if career is None:
            raise ValueError(f"Unknown career id: {career_id!r}")
        profile_tokens = set(re.findall(r"[a-z0-9]+", self.user_profile_text()))

        def hit(phrase: str) -> bool:
            words = re.findall(r"[a-z0-9]+", phrase.lower())
            return bool(words) and any(w in profile_tokens for w in words if len(w) > 2)

        matched_interests = [i for i in career.get("interests", []) if hit(i)]
        matched_traits = [t for t in career.get("personality_traits", []) if hit(t)]
        skills_have = extract_skills(self.free_text_skills, career) if self.free_text_skills else []
        skills_missing = [s for s in career.get("required_skills", []) if s not in skills_have]
        return {
            "career_id": career["id"],
            "name": career["name"],
            "matched_interests": matched_interests,
            "matched_traits": matched_traits,
            "skills_have": skills_have,
            "skills_missing": skills_missing,
        }

    def format_results(self, results: list[dict[str, Any]]) -> str:
        """Friendly final message with the top careers and a short 'why'."""
        if not results:
            return ("I could not find a clear match because most answers were skipped. "
                    "Type 'career quiz' to try again and answer a few more questions.")
        lines = ["**Your top career matches:**"]
        for rank, item in enumerate(results, start=1):
            why = self.explain_match(item["career_id"])
            reasons = (why["matched_interests"] + why["matched_traits"])[:4]
            lines.append(f"{rank}. **{item['name']}** ({item['field']}) - {item['match_percentage']}% match")
            if reasons:
                lines.append("   Why: " + ", ".join(reasons))
            if why["skills_missing"]:
                lines.append("   Skills to build: " + "; ".join(why["skills_missing"][:3]))
        if self.location_preference and "Abroad" in self.location_preference:
            lines.append("\nYou prefer working abroad: ask 'abroad scope' to see international demand for your top match.")
        lines.append("\nAsk 'roadmap', 'salary' or 'certifications' to learn more about your top match, "
                     "or say 'career quiz' to retake the quiz.")
        return "\n".join(lines)
