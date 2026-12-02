"""
chatbot/nlp.py
--------------
Bilingual Natural Language Processing (NLP) module for English and Roman Urdu.

Provides lightweight, offline text preprocessing, Roman Urdu normalization,
vocabulary building, typo correction (via ``rapidfuzz``), and career/field
mention detection without requiring external corpus downloads such as NLTK.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

# Resolve repository data paths relative to this module so imports work
# regardless of the current working directory.
_BASE_DIR = Path(__file__).resolve().parent.parent
_CAREERS_PATH = _BASE_DIR / "data" / "careers.json"
_ROMAN_URDU_MAP_PATH = _BASE_DIR / "data" / "roman_urdu_map.json"

# English stopwords (keeps question/intent words like how, what, which, want, me)
_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "into",
        "about",
        "as",
        "and",
        "or",
        "but",
        "if",
        "so",
        "than",
        "then",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "shall",
        "may",
        "might",
        "must",
        "please",
        "pls",
        "tell",
        "s",
    }
)

# Roman Urdu grammatical particles / stopwords
_ROMAN_URDU_STOPWORDS: frozenset[str] = frozenset(
    {
        "hai",
        "hain",
        "hy",
        "hn",
        "ho",
        "hoon",
        "hun",
        "tha",
        "thi",
        "the",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "me",
        "mein",
        "main",
        "mai",
        "par",
        "pe",
        "per",
        "aur",
        "to",
        "ye",
        "yeh",
        "wo",
        "woh",
        "bhi",
        "hi",
        "ne",
        "raha",
        "rahi",
        "rahe",
        "rha",
        "rhi",
        "rhe",
        "ga",
        "gi",
        "ge",
    }
)

STOPWORDS: frozenset[str] = _ENGLISH_STOPWORDS | _ROMAN_URDU_STOPWORDS

# Generic role/descriptor words that are not specific to one career or field
_GENERIC_ROLE_WORDS: frozenset[str] = frozenset(
    {
        "engineer",
        "engineering",
        "manager",
        "management",
        "analyst",
        "specialist",
        "officer",
        "consultant",
        "advisor",
        "strategist",
        "artist",
        "producer",
        "creator",
        "counselor",
        "researcher",
        "scientist",
        "designer",
        "educator",
        "expert",
        "professional",
        "lead",
        "head",
        "track",
        "field",
        "career",
        "careers",
        "job",
        "jobs",
        "work",
        "scope",
        "salary",
        "pakistan",
        "abroad",
    }
)


@lru_cache(maxsize=1)
def _load_roman_urdu_map() -> dict[str, str]:
    """Load and cache the Roman Urdu to English normalization dictionary."""
    with _ROMAN_URDU_MAP_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in data.items()}


@lru_cache(maxsize=1)
def _load_careers_data() -> list[dict[str, Any]]:
    """Load and cache the list of career entries from data/careers.json."""
    with _CAREERS_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return list(data.get("careers", []))


@lru_cache(maxsize=1)
def _get_safe_known_words() -> frozenset[str]:
    """Return valid non-career words (such as mapped query terms) to protect from typo edits."""
    words: set[str] = {
        "want",
        "become",
        "me",
        "how",
        "much",
        "what",
        "which",
        "why",
        "where",
        "when",
        "best",
        "good",
        "hard",
        "easy",
        "required",
        "info",
        "tell",
        "explain",
        "learn",
        "compare",
        "scope",
        "future",
        "career",
        "careers",
        "job",
        "salary",
        "monthly",
        "study",
        "abroad",
        "government",
        "private",
        "remote",
        "home",
        "house",
        "admission",
        "exam",
        "preparation",
        "scholarship",
        "roadmap",
        "guidance",
        "advice",
        "help",
        "degree",
        "university",
        "field",
        "skill",
        "experience",
        "interview",
        "quiz",
        "hello",
        "salam",
        "assalam",
        "hi",
        "hey",
        "thanks",
        "thank",
        "much",
        "yes",
        "no",
    }
    for mapped_value in _load_roman_urdu_map().values():
        words.update(mapped_value.split())
    return frozenset(words)


def _tokenize_clean_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, and split into alphanumeric tokens with regex."""
    if not text or not isinstance(text, str):
        return []
    lowered = text.lower()
    # Strip trailing possessive "'s" before removing punctuation
    lowered = re.sub(r"['’]s\b", "", lowered)
    # Replace remaining punctuation/symbols with spaces so slash-separated words split cleanly
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.findall(r"[a-z0-9]+", cleaned)


def preprocess(text: str) -> list[str]:
    """Clean, tokenize, and remove English and Roman Urdu stopwords from text.

    Steps:
        1. Lowercase the input text.
        2. Remove punctuation and tokenize using regular expressions.
        3. Filter out English and Roman Urdu stopwords.

    Args:
        text: Raw user message in English, Roman Urdu, or mixed language.

    Returns:
        A list of cleaned, lowercase, non-stopword tokens.
    """
    tokens = _tokenize_clean_text(text)
    return [tok for tok in tokens if tok not in STOPWORDS]


def normalize_roman_urdu(tokens: list[str]) -> list[str]:
    """Map Roman Urdu tokens to their English equivalents using roman_urdu_map.json.

    Multi-word English equivalents (e.g. ``"kitni" -> "how much"``) are split
    into individual tokens so downstream steps receive uniform single-word tokens.

    Args:
        tokens: List of cleaned tokens from :func:`preprocess`.

    Returns:
        A list of tokens with recognized Roman Urdu words translated to English.
    """
    if not tokens:
        return []

    mapping = _load_roman_urdu_map()
    normalized: list[str] = []
    for token in tokens:
        key = token.lower()
        if key in mapping:
            normalized.extend(mapping[key].split())
        else:
            normalized.append(key)
    return normalized


@lru_cache(maxsize=1)
def build_vocabulary() -> list[str]:
    """Build a sorted domain vocabulary from data/careers.json.

    Extracts tokens from all career names, field names, required skills,
    interests, and Roman Urdu keywords while excluding stopwords and 1-char tokens.

    Returns:
        Sorted list of unique lowercase vocabulary words.
    """
    careers = _load_careers_data()
    vocab: set[str] = set()

    for career in careers:
        text_sources: list[str] = [
            career.get("name", ""),
            career.get("field", ""),
        ]
        text_sources.extend(career.get("required_skills", []))
        text_sources.extend(career.get("interests", []))
        text_sources.extend(career.get("common_roman_urdu_keywords", []))

        for source in text_sources:
            for tok in _tokenize_clean_text(source):
                if len(tok) > 1 and tok not in STOPWORDS:
                    vocab.add(tok)

    return sorted(vocab)


def correct_typos(
    tokens: list[str],
    vocabulary: list[str] | set[str],
    threshold: float = 80.0,
) -> list[str]:
    """Fix spelling typos in tokens using rapidfuzz against the domain vocabulary.

    Only replaces a token when:
        - It is not already an exact match in ``vocabulary`` or known query words.
        - Its length is greater than 3 (avoids corrupting short acronyms/pronouns).
        - The best ``fuzz.ratio`` match score meets or exceeds ``threshold``.

    Args:
        tokens: List of normalized tokens.
        vocabulary: Domain vocabulary from :func:`build_vocabulary`.
        threshold: Minimum similarity score (0-100) required to replace a token.

    Returns:
        List of tokens with confident typos corrected.
    """
    if not tokens:
        return []

    vocab_list = list(vocabulary)
    vocab_set = set(vocab_list)
    safe_words = _get_safe_known_words()
    corrected: list[str] = []

    for token in tokens:
        # Leave exact vocabulary words, known query words, and short tokens untouched
        if token in vocab_set or token in safe_words or len(token) <= 3 or not vocab_list:
            corrected.append(token)
            continue

        match = process.extractOne(token, vocab_list, scorer=fuzz.ratio)
        if match is not None and match[1] >= threshold:
            corrected.append(match[0])
        else:
            corrected.append(token)

    return corrected


def _clean_phrase_tokens(phrase: str) -> list[str]:
    """Tokenize a career or field name and remove stopwords."""
    return [tok for tok in _tokenize_clean_text(phrase) if tok not in STOPWORDS]


def _score_field_matches(
    query_tokens: list[str],
    query_str: str,
    careers: list[dict[str, Any]],
) -> list[tuple[str, float]]:
    """Score each of the 10 fields against the cleaned user query."""
    fields = sorted({c.get("field", "") for c in careers if c.get("field")})
    # Count how many fields contain each token so shared words like "engineering"
    # do not single-handedly point to one field.
    token_field_freq: dict[str, int] = {}
    field_tokens_map: dict[str, list[str]] = {}
    for field in fields:
        f_tokens = _clean_phrase_tokens(field)
        field_tokens_map[field] = f_tokens
        for tok in set(f_tokens):
            token_field_freq[tok] = token_field_freq.get(tok, 0) + 1

    query_set = set(query_tokens)
    results: list[tuple[str, float]] = []

    for field in fields:
        f_tokens = field_tokens_map[field]
        distinctive_tokens = [
            t for t in f_tokens if token_field_freq.get(t, 0) == 1 and t not in _GENERIC_ROLE_WORDS
        ]
        if not distinctive_tokens:
            continue

        # Check exact or high-similarity fuzzy token hits for distinctive field words
        hits = 0
        for dt in distinctive_tokens:
            if dt in query_set or any(fuzz.ratio(qt, dt) >= 85.0 for qt in query_tokens):
                hits += 1

        if hits == 0:
            continue

        # A hit on any distinctive sub-discipline of a compound field (e.g. "design" in
        # "Media & Design" or "finance" in "Accounting & Finance") is a strong field signal.
        coverage_ratio = hits / len(distinctive_tokens)
        phrase_score = fuzz.token_set_ratio(query_str, " ".join(f_tokens))
        combined = min(
            100.0,
            round(72.0 + 20.0 * coverage_ratio + 0.08 * phrase_score, 2),
        )
        results.append((field, combined))

    results.sort(key=lambda item: item[1], reverse=True)
    return results


def find_career_mentions(text: str, threshold: float = 65.0) -> list[tuple[str, float]]:
    """Fuzzy-match user text against career names and field names in careers.json.

    Returns a ranked list of ``(career_id, score)`` tuples. When a query uses a
    broad or ambiguous term across multiple careers (such as ``"civil"``,
    ``"design"``, ``"business"``, or ``"mechanical"``) rather than a specific
    career title, returns a field-level match formatted as
    ``("field:<Field Name>", score)`` instead of guessing a single career.

    Args:
        text: Raw user query in English, Roman Urdu, or mixed language.
        threshold: Minimum match score (0-100) to include a match.

    Returns:
        Sorted list of ``(identifier, score)`` tuples in descending score order.
    """
    clean_tokens = preprocess(text)
    normalized_tokens = normalize_roman_urdu(clean_tokens)
    vocab = build_vocabulary()
    corrected_tokens = correct_typos(normalized_tokens, vocab)

    if not corrected_tokens:
        return []

    query_tokens = corrected_tokens
    query_set = set(query_tokens)
    query_str = " ".join(query_tokens)
    careers = _load_careers_data()

    # Build frequency table of distinctive words across all career names
    name_token_freq: dict[str, int] = {}
    career_name_tokens: dict[str, list[str]] = {}
    for career in careers:
        cid = career["id"]
        c_tokens = _clean_phrase_tokens(career["name"])
        career_name_tokens[cid] = c_tokens
        for tok in set(c_tokens):
            name_token_freq[tok] = name_token_freq.get(tok, 0) + 1

    # Step 1: Score specific careers based on distinctive token & phrase matching
    career_scores: list[tuple[str, float, str, int]] = []
    for career in careers:
        cid = career["id"]
        field = career["field"]
        c_tokens = career_name_tokens[cid]
        core_tokens = [t for t in c_tokens if t not in _GENERIC_ROLE_WORDS]

        # Match core career tokens (also check concatenated bigrams for "cyber security" vs "cybersecurity")
        joined_query_pairs = {
            f"{query_tokens[i]}{query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)
        }
        matched_core: list[str] = []
        for ct in core_tokens:
            if (
                ct in query_set
                or ct in joined_query_pairs
                or any(fuzz.ratio(qt, ct) >= 86.0 for qt in query_tokens if len(qt) > 2)
                or any(fuzz.ratio(jp, ct) >= 88.0 for jp in joined_query_pairs)
            ):
                matched_core.append(ct)

        if not matched_core:
            continue

        # Distinguish specific matches from single ambiguous words (e.g. "design", "business")
        role_hits = sum(1 for t in c_tokens if t in _GENERIC_ROLE_WORDS and t in query_set)
        unique_hits = sum(1 for t in matched_core if name_token_freq.get(t, 0) == 1)
        distinctive_hits = sum(1 for t in matched_core if name_token_freq.get(t, 0) <= 2)

        core_coverage = len(matched_core) / max(1, len(core_tokens))
        phrase_sim = fuzz.token_set_ratio(query_str, " ".join(c_tokens))
        if unique_hits >= 1:
            # A career-unique identifier (e.g., "doctor", "software", "pharmacist")
            # confidently identifies the career even in longer natural sentences.
            score = min(100.0, round(82.0 + 18.0 * core_coverage, 2))
        else:
            # Bonus if more than 1 career word matched or a rare word + role word matched
            specificity_bonus = (
                10.0 if (len(matched_core) >= 2 or (distinctive_hits >= 1 and role_hits >= 1)) else 0.0
            )
            score = min(
                100.0,
                round(0.55 * (core_coverage * 100.0) + 0.35 * phrase_sim + specificity_bonus, 2),
            )

        # Track whether every matched core word is broadly shared across >= 3 careers
        is_ambiguous_only = all(name_token_freq.get(t, 0) >= 3 for t in matched_core) and role_hits == 0
        career_scores.append((cid, score, field, 1 if is_ambiguous_only else 0))

    # Step 2: Score field-level matches
    field_scores = _score_field_matches(query_tokens, query_str, careers)

    # Check if the query is purely a broad/ambiguous term or explicit field mention
    # (e.g. "civil", "civil engineering", "mechanical", "design", "business", "medical")
    strong_specific = [
        (cid, sc)
        for cid, sc, _fld, amb in career_scores
        if not amb and sc >= threshold
    ]

    # If a query targets a field (e.g., "computer science", "civil engineering",
    # "mechanical", "business", "i like design") and no career-specific token outside
    # the field's own name was matched, return the field-level match instead of guessing.
    if field_scores:
        top_field, _top_field_score = field_scores[0]
        if not strong_specific:
            return [(f"field:{fld}", sc) for fld, sc in field_scores if sc >= threshold]

        top_field_tokens = set(_clean_phrase_tokens(top_field))
        top_cid, _top_csc = max(strong_specific, key=lambda x: x[1])
        top_c_all = set(career_name_tokens[top_cid])
        # Check exact or fuzzy overlap between career tokens and query tokens outside the field name
        matched_career_tokens = {
            ct
            for ct in top_c_all
            if ct in query_set or any(fuzz.ratio(qt, ct) >= 86.0 for qt in query_tokens if len(qt) > 2)
        }
        specific_non_field = matched_career_tokens - top_field_tokens
        if not specific_non_field:
            return [(f"field:{fld}", sc) for fld, sc in field_scores if sc >= threshold]

    # Otherwise return ranked specific careers (filtered by threshold)
    ranked = sorted(
        [(cid, sc) for cid, sc, _fld, _amb in career_scores if sc >= threshold],
        key=lambda item: item[1],
        reverse=True,
    )
    if ranked:
        return ranked

    # Fallback to field-level matches if any passed threshold
    return [(f"field:{fld}", sc) for fld, sc in field_scores if sc >= threshold]


def process_query(text: str) -> dict[str, Any]:
    """Run the full bilingual NLP pipeline on a student's raw message.

    Pipeline stages:
        1. ``preprocess``: lowercase, remove punctuation, regex-tokenize, drop stopwords.
        2. ``normalize_roman_urdu``: translate Roman Urdu words to English equivalents.
        3. ``correct_typos``: fuzzy-fix spelling errors against the career vocabulary.
        4. ``find_career_mentions``: detect specific careers or ambiguous field mentions.

    Args:
        text: Raw user input string.

    Returns:
        Dictionary containing:
            - ``original_text``: Original input string.
            - ``clean_tokens``: Stopword-filtered lowercase tokens.
            - ``normalized_tokens``: Tokens after Roman Urdu normalization.
            - ``corrected_tokens``: Tokens after typo correction.
            - ``detected_careers``: List of ``(career_id, score)`` for specific careers.
            - ``detected_fields``: List of ``(field_name, score)`` for field-level matches.
            - ``career_mentions``: Full combined list returned by :func:`find_career_mentions`.
    """
    clean_tokens = preprocess(text)
    normalized_tokens = normalize_roman_urdu(clean_tokens)
    vocabulary = build_vocabulary()
    corrected_tokens = correct_typos(normalized_tokens, vocabulary)
    mentions = find_career_mentions(text)

    detected_careers = [
        (ident, score) for ident, score in mentions if not ident.startswith("field:")
    ]
    detected_fields = [
        (ident.removeprefix("field:"), score)
        for ident, score in mentions
        if ident.startswith("field:")
    ]

    return {
        "original_text": text,
        "clean_tokens": clean_tokens,
        "normalized_tokens": normalized_tokens,
        "corrected_tokens": corrected_tokens,
        "detected_careers": detected_careers,
        "detected_fields": detected_fields,
        "career_mentions": mentions,
    }
