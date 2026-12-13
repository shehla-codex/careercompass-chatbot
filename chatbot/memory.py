"""
chatbot/memory.py
-----------------
Conversation memory and student profile state manager for CareerCompass.

Stores the active career/field context, last intent, user's stated skills
and interests, quiz answers, and a rolling window of the last 10 messages
so follow-up questions resolve naturally across turns.
"""

from __future__ import annotations

from collections import deque
from typing import Any


class ConversationMemory:
    """Maintains short-term conversational state and student attributes."""

    MAX_HISTORY_MESSAGES = 10

    def __init__(self) -> None:
        self.last_career_id: str | None = None
        self.last_field: str | None = None
        self.last_intent: str | None = None
        self.user_skills: list[str] = []
        self.user_interests: list[str] = []
        self.quiz_answers: dict[str, Any] = {}
        self._history: deque[dict[str, str]] = deque(maxlen=self.MAX_HISTORY_MESSAGES)

    @property
    def history(self) -> list[dict[str, str]]:
        """Return the last up to 10 messages as a list of ``{role, text}`` dicts."""
        return list(self._history)

    def add_message(self, role: str, text: str) -> None:
        """Append a message to the rolling 10-message conversation buffer."""
        self._history.append({"role": role, "text": text})

    def replace_last_assistant_message(self, text: str) -> None:
        """Replace the latest assistant message in memory (used when LLM refines a reply)."""
        items = list(self._history)
        for idx in range(len(items) - 1, -1, -1):
            if items[idx]["role"] == "assistant":
                items[idx]["text"] = text
                self._history = deque(items, maxlen=self.MAX_HISTORY_MESSAGES)
                return

    def add_skills(self, skills: list[str]) -> None:
        """Add new skills to ``user_skills`` without duplicates, preserving order."""
        existing = {s.lower() for s in self.user_skills}
        for skill in skills:
            if skill and skill.lower() not in existing:
                self.user_skills.append(skill)
                existing.add(skill.lower())

    def add_interests(self, interests: list[str]) -> None:
        """Add new interests to ``user_interests`` without duplicates, preserving order."""
        existing = {i.lower() for i in self.user_interests}
        for interest in interests:
            if interest and interest.lower() not in existing:
                self.user_interests.append(interest)
                existing.add(interest.lower())

    def update_context(
        self,
        *,
        career_id: str | None = None,
        field: str | None = None,
        intent: str | None = None,
        clear_career: bool = False,
    ) -> None:
        """Update active career, field, and intent context after a turn."""
        if clear_career:
            self.last_career_id = None
        elif career_id is not None:
            self.last_career_id = career_id

        if field is not None:
            self.last_field = field

        if intent is not None:
            self.last_intent = intent

    def reset(self) -> None:
        """Clear all remembered career context, profile data, quiz answers, and history."""
        self.last_career_id = None
        self.last_field = None
        self.last_intent = None
        self.user_skills.clear()
        self.user_interests.clear()
        self.quiz_answers.clear()
        self._history.clear()

    def summary(self) -> dict[str, Any]:
        """Return a lightweight snapshot of what the chatbot currently remembers."""
        return {
            "last_career_id": self.last_career_id,
            "last_field": self.last_field,
            "last_intent": self.last_intent,
            "user_skills": list(self.user_skills),
            "user_interests": list(self.user_interests),
            "quiz_answers": dict(self.quiz_answers),
            "message_count": len(self._history),
            "recent_messages": self.history,
        }
