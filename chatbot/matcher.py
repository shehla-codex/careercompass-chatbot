"""
chatbot/matcher.py
------------------
Skill extraction, skill-gap analysis, and career comparison engine.

Reads the 40-career knowledge base in ``data/careers.json`` and provides
fuzzy skill matching (via ``rapidfuzz``), gap percentage calculation, and
structured side-by-side career comparisons.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

_BASE_DIR = Path(__file__).resolve().parent.parent
_CAREERS_PATH = _BASE_DIR / "data" / "careers.json"

# Common non-distinctive words inside skill descriptions that should not match alone
_SKILL_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "of",
        "for",
        "in",
        "to",
        "with",
        "the",
        "a",
        "basics",
        "basic",
        "fundamentals",
        "fundamental",
        "tools",
        "systems",
        "system",
        "skills",
        "skill",
        "concepts",
        "principles",
    }
)


@lru_cache(maxsize=1)
def load_careers_bundle() -> tuple[str, list[dict[str, Any]]]:
    """Load and cache the disclaimer and career list from data/careers.json."""
    with _CAREERS_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return str(data.get("disclaimer", "")), list(data.get("careers", []))


def get_career_by_id(career_id: str) -> dict[str, Any] | None:
    """Return the career dictionary matching ``career_id``, or ``None`` if not found."""
    _, careers = load_careers_bundle()
    target = career_id.strip().lower()
    for career in careers:
        if career.get("id", "").lower() == target:
            return career
    return None


def get_careers_by_field(field_name: str) -> list[dict[str, Any]]:
    """Return all career dictionaries belonging to ``field_name`` (case-insensitive)."""
    _, careers = load_careers_bundle()
    target = field_name.strip().lower()
    return [c for c in careers if c.get("field", "").lower() == target]


def get_all_fields() -> list[str]:
    """Return the ordered list of unique career fields from data/careers.json."""
    _, careers = load_careers_bundle()
    seen: set[str] = set()
    fields: list[str] = []
    for career in careers:
        fld = career.get("field", "")
        if fld and fld not in seen:
            seen.add(fld)
            fields.append(fld)
    return fields


def _resolve_career(career: dict[str, Any] | str) -> dict[str, Any]:
    """Resolve either a career dict or career ID string into a career dict."""
    if isinstance(career, dict):
        return career
    resolved = get_career_by_id(career)
    if resolved is None:
        raise ValueError(f"Unknown career id: {career!r}")
    return resolved


def _extract_skill_candidates(skill_label: str) -> list[str]:
    """Break a composite skill label into searchable sub-phrases.

    Example: ``"3D CAD & FEA (SolidWorks, ANSYS)"`` yields
    ``["3d cad", "fea", "solidworks", "ansys"]``.
    """
    lowered = skill_label.lower()
    candidates: list[str] = []

    # Extract items inside parentheses
    for paren_group in re.findall(r"\(([^)]+)\)", lowered):
        for part in re.split(r"[,/&]", paren_group):
            cleaned = part.strip()
            if cleaned:
                candidates.append(cleaned)

    # Extract main clauses outside parentheses
    without_parens = re.sub(r"\([^)]*\)", " ", lowered)
    for part in re.split(r"[,/&]", without_parens):
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            candidates.append(cleaned)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for cand in candidates:
        if cand not in seen and cand not in _SKILL_NOISE_WORDS:
            seen.add(cand)
            unique.append(cand)
    return unique


def _phrase_matches_text(candidate: str, lowered_text: str, user_tokens: list[str], user_ngrams: list[str]) -> bool:
    """Return True if a candidate skill sub-phrase matches user text accurately or fuzzily."""
    # Special handling for symbols like C++
    if "++" in candidate:
        escaped = re.escape(candidate)
        return bool(re.search(rf"(?<!\w){escaped}(?!\w)", lowered_text))

    cand_tokens = re.findall(r"[a-z0-9]+", candidate)
    if not cand_tokens:
        return False

    # Exact word-boundary check for short acronyms/languages (e.g., "c", "r", "ui", "ux")
    if len(candidate) <= 2 or (len(cand_tokens) == 1 and len(cand_tokens[0]) <= 2):
        return bool(re.search(rf"\b{re.escape(cand_tokens[0])}\b", lowered_text))

    # Exact substring check at word boundaries
    cand_joined = " ".join(cand_tokens)
    if re.search(rf"\b{re.escape(cand_joined)}\b", lowered_text):
        return True

    # Single-word fuzzy matching (for typos like "pythn" -> "python" or "gits" -> "git")
    if len(cand_tokens) == 1:
        target = cand_tokens[0]
        return any(
            fuzz.ratio(tok, target) >= 85.0
            for tok in user_tokens
            if len(tok) >= 3
        )

    # Multi-word phrase fuzzy matching against user n-grams of similar word length
    meaningful = [t for t in cand_tokens if t not in _SKILL_NOISE_WORDS]
    if meaningful and all(
        any(fuzz.ratio(ut, mt) >= 85.0 for ut in user_tokens if len(ut) >= 3)
        for mt in meaningful
    ):
        return True

    return any(fuzz.ratio(ng, cand_joined) >= 85.0 for ng in user_ngrams)


def extract_skills(text: str, career: dict[str, Any] | str) -> list[str]:
    """Detect which of a career's ``required_skills`` the user mentioned in ``text``.

    Uses exact boundary matching for short terms/acronyms and ``rapidfuzz``
    fuzzy matching for single-word typos and multi-word skill phrases.

    Args:
        text: User message describing skills they know.
        career: Career dictionary from ``data/careers.json`` or career ID string.

    Returns:
        List of matching skill strings from ``career["required_skills"]``.
    """
    if not text or not isinstance(text, str):
        return []

    career_obj = _resolve_career(career)
    required_skills: list[str] = list(career_obj.get("required_skills", []))
    if not required_skills:
        return []

    lowered_text = text.lower()
    user_tokens = re.findall(r"[a-z0-9]+", lowered_text)
    if not user_tokens and "++" not in lowered_text:
        return []

    # Build 2-gram and 3-gram phrases from user text for multi-word skill matching
    user_ngrams: list[str] = []
    for n in (2, 3, 4):
        for i in range(len(user_tokens) - n + 1):
            user_ngrams.append(" ".join(user_tokens[i : i + n]))

    matched: list[str] = []
    for skill in required_skills:
        candidates = _extract_skill_candidates(skill)
        if any(_phrase_matches_text(cand, lowered_text, user_tokens, user_ngrams) for cand in candidates):
            matched.append(skill)

    return matched


def skill_gap(user_skills: list[str] | str, career: dict[str, Any] | str) -> dict[str, Any]:
    """Compare a user's current skills against a career's ``required_skills``.

    Args:
        user_skills: List of skill strings or free-text mentioning skills.
        career: Career dictionary or career ID string.

    Returns:
        Dictionary with ``career_id``, ``career_name``, ``skills_have``,
        ``skills_missing``, and ``match_percentage``.
    """
    career_obj = _resolve_career(career)
    required_skills: list[str] = list(career_obj.get("required_skills", []))

    if isinstance(user_skills, str):
        matched_set = set(extract_skills(user_skills, career_obj))
    else:
        combined_text = " , ".join(str(s) for s in user_skills if s)
        matched_set = set(extract_skills(combined_text, career_obj))
        # Also allow direct fuzzy phrase comparison for full skill labels
        for raw_skill in user_skills:
            clean_user = str(raw_skill).strip().lower()
            if not clean_user:
                continue
            for req in required_skills:
                if fuzz.token_set_ratio(clean_user, req.lower()) >= 85.0:
                    matched_set.add(req)

    skills_have = [s for s in required_skills if s in matched_set]
    skills_missing = [s for s in required_skills if s not in matched_set]
    total = len(required_skills)
    match_pct = round((len(skills_have) / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "career_id": career_obj["id"],
        "career_name": career_obj["name"],
        "skills_have": skills_have,
        "skills_missing": skills_missing,
        "match_percentage": match_pct,
    }


def compare_careers(id_a: str, id_b: str) -> dict[str, Any]:
    """Return a structured side-by-side comparison dictionary for two careers.

    Compares Pakistan scope, abroad scope, PKR salary ranges, required skills,
    certifications/exams, freelancing options, and higher study options.
    """
    career_a = _resolve_career(id_a)
    career_b = _resolve_career(id_b)
    disclaimer, _ = load_careers_bundle()

    skills_a = list(career_a.get("required_skills", []))
    skills_b = list(career_b.get("required_skills", []))

    # Find overlapping skill concepts using fuzzy matching
    shared_skills: list[str] = []
    for sa in skills_a:
        if any(fuzz.token_set_ratio(sa.lower(), sb.lower()) >= 75.0 for sb in skills_b):
            shared_skills.append(sa)

    return {
        "career_a": {
            "id": career_a["id"],
            "name": career_a["name"],
            "field": career_a["field"],
        },
        "career_b": {
            "id": career_b["id"],
            "name": career_b["name"],
            "field": career_b["field"],
        },
        "pakistan_scope": {
            "a": career_a.get("pakistan_scope", ""),
            "b": career_b.get("pakistan_scope", ""),
        },
        "abroad_scope": {
            "a": career_a.get("abroad_scope", ""),
            "b": career_b.get("abroad_scope", ""),
        },
        "salary_range_pkr": {
            "a": career_a.get("salary_range_pkr", {}),
            "b": career_b.get("salary_range_pkr", {}),
        },
        "required_skills": {
            "a": skills_a,
            "b": skills_b,
            "shared_skills": shared_skills,
        },
        "certifications_and_exams": {
            "a": list(career_a.get("certifications_and_exams", [])),
            "b": list(career_b.get("certifications_and_exams", [])),
        },
        "freelancing_options": {
            "a": career_a.get("freelancing_options", ""),
            "b": career_b.get("freelancing_options", ""),
        },
        "higher_study_options": {
            "a": list(career_a.get("higher_study_options", [])),
            "b": list(career_b.get("higher_study_options", [])),
        },
        "disclaimer": disclaimer,
    }
