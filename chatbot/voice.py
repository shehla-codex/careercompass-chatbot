"""
chatbot/voice.py
----------------
Voice helpers for CareerCompass: speech-to-text (the student speaks) and text-to-speech
(the chatbot reads its reply aloud).

* Speech to text uses the free Google Web Speech service through the ``SpeechRecognition``
  package. English works best. "Urdu (basic)" listens in Urdu and then maps common Urdu-script
  words to the English/Roman Urdu words the NLP pipeline already understands.
* Text to speech uses ``gTTS`` (Google Text-to-Speech) and returns MP3 bytes.

Both services need an internet connection. If a package is missing or the network is down,
every function fails politely (returns an error message or None) instead of crashing the app.
"""

from __future__ import annotations

import io
import re

LANGUAGES: dict[str, str] = {
    "English": "en-US",
    "Urdu (basic)": "ur-PK",
}

INSTALL_HINT = "Voice needs two extra packages. Run:  python -m pip install SpeechRecognition gTTS"

# Common Urdu-script words -> words the NLP pipeline understands.
URDU_WORDS: dict[str, str] = {
    "ڈاکٹر": "doctor", "انجینئر": "engineer", "انجینئرنگ": "engineering", "وکیل": "lawyer",
    "قانون": "law", "استاد": "teacher", "ٹیچر": "teacher", "نفسیات": "psychology",
    "سافٹ": "software", "سافٹ ویئر": "software", "کمپیوٹر": "computer", "ڈیٹا": "data",
    "سائنس": "science", "ڈیزائن": "design", "ڈیزائنر": "designer", "بزنس": "business",
    "اکاؤنٹنٹ": "accountant", "اکاونٹنٹ": "accountant", "فارمیسی": "pharmacy",
    "تنخواہ": "tankhwah", "تنخوا": "tankhwah", "سیلری": "salary", "نوکری": "naukri",
    "ملازمت": "naukri", "روڈ میپ": "roadmap", "راستہ": "rasta", "سکالرشپ": "scholarship",
    "اسکالرشپ": "scholarship", "وظیفہ": "wazifa", "بیرون": "bahir", "ملک": "abroad",
    "فری": "free", "لانسنگ": "lancing", "فری لانسنگ": "freelancing", "انٹرویو": "interview",
    "کوئز": "quiz", "ٹیسٹ": "test", "مدد": "madad", "بتاؤ": "batao", "بتائیں": "batao",
    "بتاو": "batao", "کتنی": "kitni", "کتنا": "kitna", "کیا": "kya", "ہے": "hai",
    "مجھے": "mujhe", "بننا": "banna", "چاہتا": "chahta", "چاہتی": "chahti", "چاہیے": "chahiye",
    "کیسے": "kaise", "اور": "aur", "سکلز": "skills", "ہنر": "skills", "مہارت": "skills",
    "شکریہ": "shukriya", "السلام": "assalam", "علیکم": "alaikum", "خدا": "khuda",
    "حافظ": "hafiz", "فیلڈ": "field", "کیریئر": "career", "کیریر": "career",
}

_URDU_RANGE = re.compile(r"[\u0600-\u06FF]+")


def urdu_script_to_roman(text: str) -> str:
    """Replace known Urdu-script words (longest phrases first) and drop the unknown ones."""
    result = text or ""
    for urdu in sorted(URDU_WORDS, key=len, reverse=True):
        result = result.replace(urdu, f" {URDU_WORDS[urdu]} ")
    result = _URDU_RANGE.sub(" ", result)  # unknown Urdu-script words cannot be understood yet
    return re.sub(r"\s+", " ", result).strip()


def clean_for_speech(text: str, max_chars: int = 600) -> str:
    """Remove Markdown symbols so the voice does not read 'star star'. Long replies are shortened."""
    cleaned = text or ""
    cleaned = re.sub(r"[*_`#>]+", "", cleaned)
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"\s*\n\s*", ". ", cleaned)
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        stop = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        cleaned = (cut[: stop + 1] if stop > 80 else cut).strip()
    return cleaned


def transcribe_audio(audio_bytes: bytes, language: str = "en-US") -> tuple[str, str | None]:
    """Turn recorded WAV audio into text. Returns (text, error_message)."""
    try:
        import speech_recognition as sr
    except ImportError:
        return "", INSTALL_HINT
    if not audio_bytes:
        return "", "No audio was recorded. Please try again."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        return "", "I could not understand the audio. Please speak clearly and try again."
    except sr.RequestError:
        return "", "The speech service could not be reached. Please check your internet connection."
    except Exception as exc:  # unreadable audio format, etc.
        return "", f"Voice input failed: {exc}"
    if language.lower().startswith("ur"):
        text = urdu_script_to_roman(text)
    text = text.strip()
    if not text:
        return "", "I could not understand the audio. Please speak clearly and try again."
    return text, None


def synthesize_speech(text: str, language: str = "en") -> bytes | None:
    """Return MP3 bytes that read ``text`` aloud, or None if speech is unavailable."""
    spoken = clean_for_speech(text)
    if not spoken:
        return None
    try:
        from gtts import gTTS

        buffer = io.BytesIO()
        gTTS(text=spoken, lang=language).write_to_fp(buffer)
        return buffer.getvalue() or None
    except Exception:
        return None
