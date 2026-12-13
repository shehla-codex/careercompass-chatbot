"""
chatbot/auth.py
---------------
Simple local accounts for CareerCompass, so every student gets their own history, favorites and
settings. Passwords are never stored: only a random salt and a PBKDF2-SHA256 hash.

This is a LOCAL project login (a JSON file on this computer). It is good for a class demo and
for keeping students' chats apart, but it is not production security (no HTTPS, no password
reset, no lock-out after wrong attempts).

Files (inside the data folder, which is ignored by Git):
    users.json              usernames with salt and password hash
    users/<username>.json   that student's chats, favorites and settings (see storage.py)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path

_BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR_ENV = "CAREERCOMPASS_DATA_DIR"  # lets tests use a temporary folder
GUEST_NAME = "guest"
USERNAME_PATTERN = re.compile(r"^[a-z0-9_.]{3,20}$")
MIN_PASSWORD_LENGTH = 6


def data_dir() -> Path:
    """Folder that holds users.json and the per-user files."""
    return Path(os.environ.get(DATA_DIR_ENV) or (_BASE_DIR / "data"))


def normalize_username(name: str) -> str:
    return (name or "").strip().lower()


class AuthStore:
    """Registers students and checks their passwords."""

    ITERATIONS = 200_000  # slow on purpose, so guessing passwords is slow too

    def __init__(self, folder: str | Path | None = None) -> None:
        self.folder = Path(folder) if folder else data_dir()
        self.path = self.folder / "users.json"
        self.users: dict[str, dict[str, str]] = self._load()

    def _load(self) -> dict[str, dict[str, str]]:
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        users = loaded.get("users") if isinstance(loaded, dict) else None
        return users if isinstance(users, dict) else {}

    def _save(self) -> bool:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix(".tmp")
            temp.write_text(json.dumps({"users": self.users}, indent=2), encoding="utf-8")
            os.replace(temp, self.path)
            return True
        except OSError:
            return False

    def _hash(self, password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, self.ITERATIONS).hex()

    def exists(self, username: str) -> bool:
        return normalize_username(username) in self.users

    def register(self, username: str, password: str) -> tuple[bool, str]:
        """Create an account. Returns (success, message to show the student)."""
        name = normalize_username(username)
        if not USERNAME_PATTERN.match(name):
            return False, "Username must be 3-20 characters: letters, numbers, dot or underscore."
        if name == GUEST_NAME or name in self.users:
            return False, "This username is already taken. Please choose another one."
        if len(password or "") < MIN_PASSWORD_LENGTH:
            return False, f"Password must have at least {MIN_PASSWORD_LENGTH} characters."
        salt = secrets.token_bytes(16)
        self.users[name] = {
            "salt": salt.hex(),
            "hash": self._hash(password, salt),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        if not self._save():
            del self.users[name]
            return False, "The account could not be saved on this computer."
        return True, "Account created. Welcome to CareerCompass!"

    def verify(self, username: str, password: str) -> bool:
        """True only when the username exists and the password matches."""
        record = self.users.get(normalize_username(username))
        if not record or not password:
            return False
        try:
            expected = record["hash"]
            actual = self._hash(password, bytes.fromhex(record["salt"]))
        except (KeyError, ValueError):
            return False
        return hmac.compare_digest(expected, actual)

    def user_data_path(self, username: str) -> Path:
        """Where this student's chats, favorites and settings are saved."""
        name = normalize_username(username)
        if name != GUEST_NAME and not USERNAME_PATTERN.match(name):
            raise ValueError("Invalid username")
        return self.folder / "users" / f"{name}.json"
