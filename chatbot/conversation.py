"""
chatbot/conversation.py
-----------------------
Stateful conversation manager and console runner for CareerCompass.

Connects the bilingual NLP pipeline (``chatbot/nlp.py``), intent classifier
(``chatbot/intents.py``), career matcher/comparator (``chatbot/matcher.py``),
and conversation memory (``chatbot/memory.py``) to deliver concise, localized
career guidance for Pakistani students.

Run interactively from the repository root with:
    python -m chatbot.conversation
"""

from __future__ import annotations

import re
from typing import Any

from chatbot.intents import IntentClassifier
from chatbot.matcher import (
    compare_careers,
    extract_skills,
    get_all_fields,
    get_career_by_id,
    get_careers_by_field,
    load_careers_bundle,
    skill_gap,
)
from chatbot.memory import ConversationMemory
from chatbot.nlp import process_query

# Distinctive Roman Urdu markers (excluding words that collide with standard English like "me"/"to")
_ROMAN_URDU_MARKERS: frozenset[str] = frozenset(
    {
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "ko",
        "mein",
        "aur",
        "mujhe",
        "mjhe",
        "mjhy",
        "mujy",
        "batao",
        "batain",
        "bataiye",
        "kitni",
        "kitna",
        "kitne",
        "kya",
        "kia",
        "tankhwah",
        "tankha",
        "tankhwa",
        "naukri",
        "nokri",
        "parhai",
        "parhna",
        "banna",
        "banu",
        "banoon",
        "bahir",
        "bahar",
        "wazifa",
        "rasta",
        "tareeqa",
        "tarika",
        "chahiye",
        "chahye",
        "kaise",
        "kese",
        "konsa",
        "konsi",
        "kaunsa",
        "kaunsi",
        "shukriya",
        "meherbani",
        "jazakallah",
        "salam",
        "assalam",
        "assalamualaikum",
        "aoa",
        "khuda",
        "allah",
        "hafiz",
        "uska",
        "uski",
        "iske",
        "iska",
        "dono",
        "farq",
        "fark",
        "muqabla",
        "shuru",
        "karo",
        "karun",
        "karna",
        "krna",
        "sarkari",
        "mawaqay",
        "maloomat",
        "mashwara",
        "taiyari",
        "tayari",
        "shoba",
        "behtar",
        "behtreen",
        "seekhna",
        "zaroori",
        "paise",
        "paisa",
        "kamai",
        "mahana",
        "madad",
        "samjhao",
        "dikhao",
        "chalta",
        "milenge",
        "pasand",
        "hoon",
        "hun",
    }
)

_EXIT_PATTERN = re.compile(
    r"\b(?:exit|quit|bye|goodbye|bye\s+bye|allah\s+hafiz|khuda\s+hafiz|fi\s+amanillah)\b",
    re.IGNORECASE,
)

_INTENT_SUGGESTIONS: dict[str, str] = {
    "career_info": "asking for an overview of a career (e.g., \"Tell me about Software Engineer\")",
    "salary": "checking PKR salary ranges (e.g., \"What is the salary of a Doctor?\")",
    "roadmap": "getting a step-by-step career roadmap (e.g., \"How to become a Data Scientist?\")",
    "certifications": "checking Pakistani entry tests & certifications (e.g., \"PEC or MDCAT details\")",
    "higher_study": "exploring MS/PhD and scholarships (e.g., \"Scholarships for MS abroad\")",
    "abroad_scope": "checking international job demand (e.g., \"Abroad scope for Civil Engineer\")",
    "freelancing": "learning about freelancing options (e.g., \"Freelancing for UI/UX Designer\")",
    "skill_gap": "checking required skills or skill gaps (e.g., \"I know Python, what else for AI?\")",
    "compare_careers": "comparing two careers (e.g., \"Compare Software Engineer vs Data Scientist\")",
    "list_fields": "listing all 10 supported career fields (e.g., \"Show all 10 fields\")",
    "career_quiz": "taking a career match quiz (e.g., \"Start career quiz\")",
    "mock_interview": "practicing interview questions (e.g., \"Start mock interview\")",
    "help": "seeing what CareerCompass can do (e.g., \"Help\")",
}


class ConversationManager:
    """Orchestrates NLP, intent prediction, career matching, and memory across turns."""

    def __init__(
        self,
        classifier: IntentClassifier | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        self.classifier = classifier if classifier is not None else IntentClassifier()
        self.memory = memory if memory is not None else ConversationMemory()
        self.disclaimer, _ = load_careers_bundle()

    @staticmethod
    def _is_roman_urdu(text: str) -> bool:
        """Return True if the raw text contains Roman Urdu tokens."""
        tokens = set(re.findall(r"[a-z]+", text.lower()))
        return bool(tokens & _ROMAN_URDU_MARKERS)

    @staticmethod
    def _with_roman_urdu_closing(reply: str, is_roman_urdu: bool, farewell: bool = False) -> str:
        """Append a brief Roman Urdu line when the student wrote in Roman Urdu."""
        if not is_roman_urdu:
            return reply
        closing = (
            "Khuda Hafiz! Apne career ke liye behtareen faislay karein."
            if farewell
            else "Mazeed maloomat chahiye to zaroor poochein!"
        )
        return f"{reply}\n\n{closing}"

    def _format_disclaimer(self) -> str:
        """Return a concise disclaimer block for salary and scholarship replies."""
        return (
            f"Note: {self.disclaimer or 'Salary, scholarship, and exam information is approximate and should be verified from official sources.'}"
        )

    def _format_field_prompt(self, field_name: str) -> str:
        """List all careers in ``field_name`` and ask the student which one to explore."""
        careers = get_careers_by_field(field_name)
        lines = [f"Here are the careers under **{field_name}**:"]
        for idx, career in enumerate(careers, start=1):
            lines.append(f"{idx}. **{career['name']}** — {career['description'].split('.')[0]}.")
        lines.append("Which one would you like to explore?")
        return "\n".join(lines)

    def _format_career_reply(
        self,
        intent: str,
        career: dict[str, Any],
        user_text: str,
    ) -> str:
        """Build a concise, factual reply from ``data/careers.json`` for a specific career."""
        name = career["name"]
        field = career["field"]

        if intent == "career_info":
            return (
                f"**{name}** ({field})\n"
                f"{career['description']}\n"
                f"**Pakistan Scope:** {career['pakistan_scope']}\n"
                f"You can ask about its salary, roadmap, required skills, certifications, or abroad scope."
            )

        if intent == "salary":
            sal = career["salary_range_pkr"]
            return (
                f"**Approximate Monthly Salary for {name} (Pakistan):**\n"
                f"- Entry-level: {sal['entry']}\n"
                f"- Mid-level: {sal['mid']}\n"
                f"- Senior-level: {sal['senior']}\n\n"
                f"{self._format_disclaimer()}"
            )

        if intent == "roadmap":
            steps = "\n".join(
                f"{i}. {step}" for i, step in enumerate(career["roadmap_steps"], start=1)
            )
            return f"**Step-by-Step Roadmap for {name}:**\n{steps}"

        if intent == "certifications":
            certs = "\n".join(f"- {item}" for item in career["certifications_and_exams"])
            return (
                f"**Certifications & Exams for {name}:**\n{certs}\n\n"
                f"Note: Exam rules and registration criteria can change—please verify from official bodies."
            )

        if intent == "higher_study":
            opts = "\n".join(f"- {item}" for item in career["higher_study_options"])
            return (
                f"**Higher Study & Scholarship Options for {name}:**\n{opts}\n\n"
                f"{self._format_disclaimer()}"
            )

        if intent == "abroad_scope":
            return f"**Abroad Scope for {name}:**\n{career['abroad_scope']}"

        if intent == "freelancing":
            return f"**Freelancing Options for {name}:**\n{career['freelancing_options']}"

        if intent == "skill_gap":
            # Combine skills extracted from the current message with any remembered user skills
            newly_found = extract_skills(user_text, career)
            self.memory.add_skills(newly_found)
            if self.memory.user_skills:
                gap = skill_gap(self.memory.user_skills, career)
                have_str = ", ".join(gap["skills_have"]) if gap["skills_have"] else "None matched yet"
                missing_str = (
                    ", ".join(gap["skills_missing"])
                    if gap["skills_missing"]
                    else "None — great match!"
                )
                return (
                    f"**Skill-Gap Analysis for {name}:**\n"
                    f"- **Match:** {gap['match_percentage']}%\n"
                    f"- **Skills you have:** {have_str}\n"
                    f"- **Skills to learn next:** {missing_str}"
                )
            reqs = "\n".join(f"- {s}" for s in career["required_skills"])
            return (
                f"**Required Skills for {name}:**\n{reqs}\n\n"
                f"Tell me which skills you already know, and I'll calculate your skill gap!"
            )

        # Fallback to career overview for any other career-bound intent
        return (
            f"**{name}** ({field})\n"
            f"{career['description']}\n"
            f"**Pakistan Scope:** {career['pakistan_scope']}"
        )

    def _format_comparison_reply(self, id_a: str, id_b: str) -> str:
        """Build a concise side-by-side comparison reply for two career IDs."""
        comp = compare_careers(id_a, id_b)
        ca = comp["career_a"]
        cb = comp["career_b"]
        sal_a = comp["salary_range_pkr"]["a"]
        sal_b = comp["salary_range_pkr"]["b"]

        return (
            f"**Comparison: {ca['name']} vs. {cb['name']}**\n"
            f"- **Pakistan Scope:**\n"
            f"  - *{ca['name']}:* {comp['pakistan_scope']['a']}\n"
            f"  - *{cb['name']}:* {comp['pakistan_scope']['b']}\n"
            f"- **Abroad Scope:**\n"
            f"  - *{ca['name']}:* {comp['abroad_scope']['a']}\n"
            f"  - *{cb['name']}:* {comp['abroad_scope']['b']}\n"
            f"- **Entry / Mid Salary (PKR):**\n"
            f"  - *{ca['name']}:* {sal_a.get('entry', 'N/A')} | Mid: {sal_a.get('mid', 'N/A')}\n"
            f"  - *{cb['name']}:* {sal_b.get('entry', 'N/A')} | Mid: {sal_b.get('mid', 'N/A')}\n"
            f"- **Freelancing:**\n"
            f"  - *{ca['name']}:* {comp['freelancing_options']['a']}\n"
            f"  - *{cb['name']}:* {comp['freelancing_options']['b']}\n\n"
            f"{self._format_disclaimer()}"
        )

    def _format_smart_fallback(self, top_3: list[tuple[str, float]]) -> str:
        """Build a helpful fallback suggesting top-3 likely intents and example questions."""
        suggestions: list[str] = []
        for tag, _score in top_3[:3]:
            if tag in _INTENT_SUGGESTIONS:
                suggestions.append(f"- {_INTENT_SUGGESTIONS[tag]}")

        if not suggestions:
            suggestions = [
                f"- {_INTENT_SUGGESTIONS['career_info']}",
                f"- {_INTENT_SUGGESTIONS['salary']}",
                f"- {_INTENT_SUGGESTIONS['roadmap']}",
            ]

        return (
            "I didn't quite understand that. Did you mean one of these?\n"
            + "\n".join(suggestions)
            + "\n\nTry asking something like:\n"
            '- "Tell me about Software Engineer"\n'
            '- "Doctor ki tankhwah kitni hai?"\n'
            '- "Show all 10 career fields"'
        )

    def respond(self, user_text: str) -> dict[str, Any]:
        """Process one user turn, update memory, and return response + metadata."""
        raw_text = (user_text or "").strip()
        is_roman_urdu = self._is_roman_urdu(raw_text)

        if not raw_text:
            fallback = self._format_smart_fallback([])
            return {
                "reply": fallback,
                "intent": "unknown",
                "confidence": 0.0,
                "detected_career": None,
                "detected_field": None,
                "explanation": {"intent": "unknown", "confidence": 0.0, "top_features": []},
                "should_exit": False,
            }

        self.memory.add_message("user", raw_text)

        nlp_result = process_query(raw_text)
        prediction = self.classifier.predict(raw_text)
        explanation = self.classifier.explain(raw_text)

        raw_intent = prediction["intent"]
        confidence = prediction["confidence"]
        top_3 = prediction["top_3"]

        detected_careers: list[tuple[str, float]] = nlp_result["detected_careers"]
        detected_fields: list[tuple[str, float]] = nlp_result["detected_fields"]

        # 1. Explicit exit / goodbye handling
        if raw_intent == "goodbye" or _EXIT_PATTERN.search(raw_text):
            effective_intent = "goodbye"
            reply = self._with_roman_urdu_closing(
                "Goodbye! Best of luck with your career journey.",
                is_roman_urdu,
                farewell=True,
            )
            self.memory.update_context(intent=effective_intent)
            self.memory.add_message("assistant", reply)
            return {
                "reply": reply,
                "intent": effective_intent,
                "confidence": confidence,
                "detected_career": self.memory.last_career_id,
                "detected_field": self.memory.last_field,
                "explanation": explanation,
                "should_exit": True,
            }

        # 2. Resolve career or field from current message or memory
        active_career_id: str | None = None
        active_field: str | None = None
        field_only_mention = False

        if detected_careers:
            active_career_id = detected_careers[0][0]
            career_obj = get_career_by_id(active_career_id)
            active_field = career_obj["field"] if career_obj else None
        elif detected_fields:
            active_field = detected_fields[0][0]
            active_career_id = None
            field_only_mention = True
        else:
            # Follow-up question: fall back to remembered career and field
            active_career_id = self.memory.last_career_id
            active_field = self.memory.last_field

        # Capture any skills or interests mentioned in the message
        if active_career_id:
            active_career_obj = get_career_by_id(active_career_id)
            if active_career_obj:
                found_skills = extract_skills(raw_text, active_career_obj)
                self.memory.add_skills(found_skills)
                token_set = set(nlp_result["corrected_tokens"])
                matched_interests = [
                    intr
                    for intr in active_career_obj.get("interests", [])
                    if set(intr.lower().split()) & token_set
                ]
                self.memory.add_interests(matched_interests)
        else:
            found_skills = []

        # 3. Override unknown intent when skills, career, or field were clearly detected
        effective_intent = raw_intent
        if effective_intent == "unknown":
            if found_skills and active_career_id and top_3 and top_3[0][0] == "skill_gap":
                effective_intent = "skill_gap"
            elif detected_careers or detected_fields:
                effective_intent = "career_info"
            elif found_skills and active_career_id:
                effective_intent = "skill_gap"

        # 4. Generate reply based on intent and resolved career/field
        should_exit = False
        if effective_intent == "greeting":
            reply = (
                "Assalam-o-Alaikum! Welcome to **CareerCompass**. "
                "I can guide you across 10 career fields in Pakistan—ask me about careers, "
                "salaries, roadmaps, skills, certifications, or scholarships."
            )
            self.memory.update_context(intent=effective_intent)

        elif effective_intent == "thanks":
            reply = "You're very welcome! Let me know if you'd like to explore anything else."
            self.memory.update_context(intent=effective_intent)

        elif effective_intent == "help":
            reply = (
                "Here is how I can help you:\n"
                "- **Career Info & Fields:** Explore 40 careers across 10 fields\n"
                "- **Salaries & Scope:** Approximate PKR salaries, Pakistan & abroad scope\n"
                "- **Roadmaps & Exams:** Step-by-step plans, PEC/MDCAT/LAT/CA exams & scholarships\n"
                "- **Skill Gap & Compare:** Check missing skills or compare two careers\n"
                "- **Bilingual:** Ask in English or Roman Urdu!"
            )
            self.memory.update_context(intent=effective_intent)

        elif effective_intent == "list_fields":
            fields = get_all_fields()
            field_list = "\n".join(f"{i}. {fld}" for i, fld in enumerate(fields, start=1))
            reply = (
                f"CareerCompass covers these **10 career fields**:\n{field_list}\n\n"
                f"Which field would you like to explore?"
            )
            self.memory.update_context(intent=effective_intent)

        elif effective_intent == "career_quiz":
            reply = (
                "I'd love to help you find your best career match! "
                "Tell me your favorite subjects or interests (for example: coding, biology, "
                "design, numbers, helping people, or machines), or use the Career Quiz in the app."
            )
            self.memory.update_context(intent=effective_intent)

        elif effective_intent == "mock_interview":
            target_name = (
                get_career_by_id(active_career_id)["name"]
                if active_career_id and get_career_by_id(active_career_id)
                else "your chosen field"
            )
            reply = (
                f"Great idea! Let's prepare for **{target_name}**.\n"
                f"Start by answering: *Why are you interested in {target_name}, and what is one skill "
                f"or project you are proud of?* (Tell me your target career anytime to tailor the questions.)"
            )
            self.memory.update_context(
                career_id=active_career_id,
                field=active_field,
                intent=effective_intent,
            )

        elif effective_intent == "compare_careers":
            if len(detected_careers) >= 2:
                id_a, id_b = detected_careers[0][0], detected_careers[1][0]
                reply = self._format_comparison_reply(id_a, id_b)
                self.memory.update_context(
                    career_id=id_a,
                    field=get_career_by_id(id_a)["field"],
                    intent=effective_intent,
                )
            elif (
                len(detected_careers) == 1
                and self.memory.last_career_id
                and self.memory.last_career_id != detected_careers[0][0]
            ):
                id_a = self.memory.last_career_id
                id_b = detected_careers[0][0]
                reply = self._format_comparison_reply(id_a, id_b)
                self.memory.update_context(
                    career_id=id_b,
                    field=get_career_by_id(id_b)["field"],
                    intent=effective_intent,
                )
            elif len(detected_fields) >= 2:
                fld_a, fld_b = detected_fields[0][0], detected_fields[1][0]
                careers_a = ", ".join(c["name"] for c in get_careers_by_field(fld_a))
                careers_b = ", ".join(c["name"] for c in get_careers_by_field(fld_b))
                reply = (
                    f"**Comparing Fields: {fld_a} vs. {fld_b}**\n"
                    f"- **{fld_a} careers:** {careers_a}\n"
                    f"- **{fld_b} careers:** {careers_b}\n\n"
                    f"Pick one career from each (for example, *\"Compare Structural Engineer and HVAC Engineer\"*) for a detailed side-by-side view."
                )
                self.memory.update_context(field=fld_a, intent=effective_intent, clear_career=True)
            else:
                reply = (
                    "Please name two careers you want to compare—for example: "
                    "*\"Compare Software Engineer and Data Scientist\"*."
                )
                self.memory.update_context(intent=effective_intent)

        elif field_only_mention and active_field:
            reply = self._format_field_prompt(active_field)
            self.memory.update_context(
                field=active_field,
                intent=effective_intent,
                clear_career=True,
            )

        elif effective_intent in {
            "career_info",
            "salary",
            "roadmap",
            "certifications",
            "higher_study",
            "abroad_scope",
            "freelancing",
            "skill_gap",
        }:
            if active_career_id:
                career_obj = get_career_by_id(active_career_id)
                if career_obj:
                    reply = self._format_career_reply(effective_intent, career_obj, raw_text)
                    self.memory.update_context(
                        career_id=active_career_id,
                        field=career_obj["field"],
                        intent=effective_intent,
                    )
                else:
                    reply = self._format_smart_fallback(top_3)
            elif active_field:
                reply = self._format_field_prompt(active_field)
                self.memory.update_context(field=active_field, intent=effective_intent)
            else:
                reply = (
                    "Which career or field are you asking about? "
                    "For example, mention *Software Engineer*, *Medical Doctor*, *CA / ACCA*, or *Civil Engineering*."
                )
                self.memory.update_context(intent=effective_intent)

        else:
            reply = self._format_smart_fallback(top_3)
            self.memory.update_context(intent="unknown")

        final_reply = self._with_roman_urdu_closing(reply, is_roman_urdu, farewell=should_exit)
        self.memory.add_message("assistant", final_reply)

        return {
            "reply": final_reply,
            "intent": effective_intent,
            "confidence": confidence,
            "detected_career": self.memory.last_career_id if not field_only_mention else None,
            "detected_field": self.memory.last_field,
            "explanation": explanation,
            "should_exit": should_exit,
        }


def run_console() -> None:
    """Launch an interactive CareerCompass chat session in the terminal."""
    manager = ConversationManager()
    print("CareerCompass (CS-280) — Ask in English or Roman Urdu. Type 'exit' or 'bye' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCareerCompass: Khuda Hafiz! Best of luck.")
            break

        if not user_input:
            continue

        result = manager.respond(user_input)
        print(f"\nCareerCompass: {result['reply']}\n")
        if result["should_exit"]:
            break


if __name__ == "__main__":
    run_console()
