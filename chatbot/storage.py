"""
chatbot/storage.py
------------------
Saves CareerCompass data on disk so the chatbot REMEMBERS between sessions.

Everything lives in one small JSON file (default: ``data/user_data.json``):
    settings       theme, voice options
    chats          every saved conversation (messages + a snapshot of the chatbot memory)
    favorites      careers the student starred
    explored       careers the student has looked at
    last_quiz      result of the latest career quiz
    roadmap_done   which roadmap steps the student ticked, per career
    profile        skills and interests remembered across ALL chats

The file is written atomically (temp file + replace) so a crash cannot corrupt it, and a
missing or damaged file simply starts a fresh profile.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

_BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PATH = _BASE_DIR / "data" / "user_data.json"
ENV_PATH_VARIABLE = "CAREERCOMPASS_USER_DATA"  # lets tests use a temporary file
MAX_CHATS = 200

DEFAULT_SETTINGS: dict[str, Any] = {
    "theme": "light",
    "auto_speak": True,
    "voice_language": "English",
    "smart_mode": True,
    "llm_provider": "gemini",
    "llm_model": "auto",
}


def _empty_data() -> dict[str, Any]:
    return {
        "settings": dict(DEFAULT_SETTINGS),
        "chats": [],
        "favorites": [],
        "explored": [],
        "last_quiz": [],
        "assessment": {},
        "roadmap_done": {},
        "profile": {"skills": [], "interests": []},
    }


def _unique_extend(target: list[str], items: list[str]) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)


def snapshot_memory(memory: Any) -> dict[str, Any]:
    """Copy everything important from a ConversationMemory into plain JSON-friendly data."""
    summary = memory.summary()
    return {
        "last_career_id": summary["last_career_id"],
        "last_field": summary["last_field"],
        "last_intent": summary["last_intent"],
        "user_skills": list(summary["user_skills"]),
        "user_interests": list(summary["user_interests"]),
        "quiz_answers": dict(summary["quiz_answers"]),
        "history": [{"role": m["role"], "text": m["text"]} for m in memory.history],
    }


def restore_memory(memory: Any, snapshot: dict[str, Any]) -> None:
    """Load a snapshot back into a ConversationMemory (uses only its public methods)."""
    memory.reset()
    memory.update_context(
        career_id=snapshot.get("last_career_id"),
        field=snapshot.get("last_field"),
        intent=snapshot.get("last_intent"),
    )
    memory.add_skills(list(snapshot.get("user_skills", [])))
    memory.add_interests(list(snapshot.get("user_interests", [])))
    for key, value in dict(snapshot.get("quiz_answers", {})).items():
        memory.quiz_answers[key] = value
    for item in snapshot.get("history", []):
        memory.add_message(item["role"], item["text"])


class UserStore:
    """Reads and writes the CareerCompass JSON file."""

    def __init__(self, path: str | Path | None = None) -> None:
        chosen = path or os.environ.get(ENV_PATH_VARIABLE) or DEFAULT_PATH
        self.path = Path(chosen)
        self.data: dict[str, Any] = self._load()

    # ---------------------------------------------------------------- file I/O
    def _load(self) -> dict[str, Any]:
        data = _empty_data()
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return data
        if not isinstance(loaded, dict):
            return data
        for key, default in data.items():
            value = loaded.get(key)
            if isinstance(value, type(default)):
                data[key] = {**default, **value} if isinstance(default, dict) and key == "settings" else value
        data["profile"] = {**_empty_data()["profile"], **(data["profile"] if isinstance(data["profile"], dict) else {})}
        return data

    def save(self) -> bool:
        """Write the file atomically. Returns False if the disk could not be written."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(self.path.suffix + ".tmp")
            temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            os.replace(temp, self.path)
            return True
        except OSError:
            return False

    # ---------------------------------------------------------------- settings
    def get_setting(self, key: str) -> Any:
        return self.data["settings"].get(key, DEFAULT_SETTINGS.get(key))

    def set_setting(self, key: str, value: Any) -> None:
        self.data["settings"][key] = value
        self.save()

    # ------------------------------------------------------------------- chats
    @staticmethod
    def new_chat_id() -> str:
        return f"chat-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"

    def save_chat(
        self,
        chat_id: str,
        messages: list[dict[str, Any]],
        memory_snapshot: dict[str, Any],
        now: datetime | None = None,
    ) -> bool:
        """Create or update a chat. Chats without any user message are not saved."""
        first_user = next((m["content"] for m in messages if m["role"] == "user"), None)
        if first_user is None:
            return False
        stamp = (now or datetime.now()).isoformat(timespec="seconds")
        title = first_user.strip().replace("\n", " ")
        title = title if len(title) <= 45 else title[:42].rstrip() + "..."
        clean_messages = json.loads(json.dumps(messages, default=str))
        existing = self.get_chat(chat_id)
        record = {
            "id": chat_id,
            "title": title,
            "created": existing["created"] if existing else stamp,
            "updated": stamp,
            "messages": clean_messages,
            "memory": json.loads(json.dumps(memory_snapshot, default=str)),
        }
        chats = [c for c in self.data["chats"] if c["id"] != chat_id]
        chats.append(record)
        chats.sort(key=lambda c: c["updated"], reverse=True)
        self.data["chats"] = chats[:MAX_CHATS]
        return self.save()

    def list_chats(self) -> list[dict[str, Any]]:
        """Short summaries, newest first."""
        return [
            {
                "id": c["id"],
                "title": c["title"],
                "updated": c["updated"],
                "message_count": sum(1 for m in c["messages"] if m["role"] == "user"),
            }
            for c in sorted(self.data["chats"], key=lambda c: c["updated"], reverse=True)
        ]

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        for chat in self.data["chats"]:
            if chat["id"] == chat_id:
                return chat
        return None

    def delete_chat(self, chat_id: str) -> bool:
        before = len(self.data["chats"])
        self.data["chats"] = [c for c in self.data["chats"] if c["id"] != chat_id]
        deleted = len(self.data["chats"]) < before
        if deleted:
            self.save()
        return deleted

    def clear_chats(self) -> None:
        self.data["chats"] = []
        self.save()

    # --------------------------------------------------------------- favorites
    def favorites(self) -> list[str]:
        return list(self.data["favorites"])

    def is_favorite(self, career_id: str) -> bool:
        return career_id in self.data["favorites"]

    def toggle_favorite(self, career_id: str) -> bool:
        """Star or un-star a career. Returns True when it is now a favorite."""
        if career_id in self.data["favorites"]:
            self.data["favorites"].remove(career_id)
            now_favorite = False
        else:
            self.data["favorites"].append(career_id)
            now_favorite = True
        self.save()
        return now_favorite

    # ---------------------------------------------------------------- explored
    def explored(self) -> list[str]:
        return list(self.data["explored"])

    def add_explored(self, career_id: str | None) -> None:
        if career_id and career_id not in self.data["explored"]:
            self.data["explored"].append(career_id)
            self.save()

    # -------------------------------------------------------------------- quiz
    def last_quiz(self) -> list[dict[str, Any]]:
        return list(self.data["last_quiz"])

    def set_last_quiz(self, results: list[dict[str, Any]]) -> None:
        self.data["last_quiz"] = [
            {k: item[k] for k in ("career_id", "name", "field", "match_percentage") if k in item}
            for item in results
        ]
        self.save()

    def get_assessment(self) -> dict[str, Any]:
        """Return rich submitted assessment context (answers, strengths, weaknesses, matches)."""
        raw = self.data.get("assessment")
        return dict(raw) if isinstance(raw, dict) else {}

    def set_assessment(self, assessment: dict[str, Any]) -> None:
        """Persist submitted assessment details so the AI counselor can personalize advice."""
        self.data["assessment"] = json.loads(json.dumps(assessment, default=str))
        self.save()

    # ----------------------------------------------------------------- roadmap
    def get_roadmap_done(self, career_id: str, steps: int) -> list[bool]:
        saved = [bool(flag) for flag in self.data["roadmap_done"].get(career_id, [])]
        return (saved + [False] * steps)[:steps]

    def set_roadmap_done(self, career_id: str, flags: list[bool]) -> None:
        self.data["roadmap_done"][career_id] = [bool(flag) for flag in flags]
        self.save()

    # ----------------------------------------------------------------- profile
    def profile(self) -> dict[str, list[str]]:
        return {
            "skills": list(self.data["profile"].get("skills", [])),
            "interests": list(self.data["profile"].get("interests", [])),
        }

    def update_profile(self, skills: list[str], interests: list[str]) -> None:
        """Remember skills and interests across chats (merged, no duplicates)."""
        profile = self.data["profile"]
        profile.setdefault("skills", [])
        profile.setdefault("interests", [])
        before = (list(profile["skills"]), list(profile["interests"]))
        _unique_extend(profile["skills"], list(skills))
        _unique_extend(profile["interests"], list(interests))
        if (profile["skills"], profile["interests"]) != before:
            self.save()
