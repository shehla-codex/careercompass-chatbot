"""
tests/test_voice.py
-------------------
Tests for speech-to-text and text-to-speech helpers in ``chatbot/voice.py``.
The real speech services need internet, so tiny fake modules stand in for them.
"""

import sys
import types

from chatbot.voice import (
    INSTALL_HINT,
    LANGUAGES,
    URDU_WORDS,
    clean_for_speech,
    synthesize_speech,
    transcribe_audio,
    urdu_script_to_roman,
)


def install_fake_speech_recognition(monkeypatch, text="tell me about software engineer", raises=None):
    """A fake `speech_recognition` module; `raises` is the name of the error to simulate."""
    module = types.ModuleType("speech_recognition")
    seen = {}

    class UnknownValueError(Exception):
        pass

    class RequestError(Exception):
        pass

    class AudioFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Recognizer:
        def record(self, source):
            return "AUDIO"

        def recognize_google(self, audio, language="en-US"):
            seen["language"] = language
            if raises == "unknown":
                raise UnknownValueError()
            if raises == "request":
                raise RequestError()
            if raises == "other":
                raise ValueError("bad file")
            return text

    module.UnknownValueError, module.RequestError = UnknownValueError, RequestError
    module.AudioFile, module.Recognizer = AudioFile, Recognizer
    monkeypatch.setitem(sys.modules, "speech_recognition", module)
    return seen


def test_languages_offer_english_and_basic_urdu():
    assert LANGUAGES["English"] == "en-US"
    assert LANGUAGES["Urdu (basic)"] == "ur-PK"


def test_clean_for_speech_removes_markdown_symbols_and_links():
    spoken = clean_for_speech("**Salary** for *Doctor*:\n- Entry: PKR 60,000\n- Mid: PKR 150,000\nSee https://example.com")
    assert "*" not in spoken and "#" not in spoken and "http" not in spoken
    assert "Salary for Doctor" in spoken
    assert "Entry: PKR 60,000" in spoken


def test_clean_for_speech_shortens_long_text_at_a_sentence_end():
    text = "This is a sentence about careers. " * 40
    spoken = clean_for_speech(text, max_chars=200)
    assert len(spoken) <= 200
    assert spoken.endswith(".")


def test_clean_for_speech_handles_empty_text():
    assert clean_for_speech("") == ""
    assert clean_for_speech("***") == ""


def test_urdu_words_are_mapped_and_unknown_urdu_words_are_dropped():
    assert urdu_script_to_roman("ڈاکٹر کی تنخواہ کتنی ہے") == "doctor tankhwah kitni hai"
    assert urdu_script_to_roman("سافٹ ویئر انجینئر بننا چاہتا ہوں") == "software engineer banna chahta"
    assert urdu_script_to_roman("") == ""


def test_urdu_word_list_only_contains_non_empty_mappings():
    assert len(URDU_WORDS) >= 50
    assert all(urdu.strip() and roman.strip() for urdu, roman in URDU_WORDS.items())


def test_transcribe_returns_the_recognised_text(monkeypatch):
    seen = install_fake_speech_recognition(monkeypatch, text="  tell me about software engineer ")
    text, error = transcribe_audio(b"RIFFdata", "en-US")
    assert (text, error) == ("tell me about software engineer", None)
    assert seen["language"] == "en-US"


def test_urdu_transcript_is_converted_to_words_the_chatbot_understands(monkeypatch):
    seen = install_fake_speech_recognition(monkeypatch, text="ڈاکٹر کی تنخواہ کتنی ہے")
    text, error = transcribe_audio(b"RIFFdata", "ur-PK")
    assert error is None and text == "doctor tankhwah kitni hai"
    assert seen["language"] == "ur-PK"


def test_urdu_transcript_with_only_unknown_words_gives_an_error(monkeypatch):
    install_fake_speech_recognition(monkeypatch, text="بہت خوبصورت موسم")
    text, error = transcribe_audio(b"RIFFdata", "ur-PK")
    assert text == "" and "could not understand" in error


def test_transcribe_reports_each_kind_of_failure(monkeypatch):
    install_fake_speech_recognition(monkeypatch, raises="unknown")
    assert "could not understand" in transcribe_audio(b"x", "en-US")[1]
    install_fake_speech_recognition(monkeypatch, raises="request")
    assert "internet" in transcribe_audio(b"x", "en-US")[1]
    install_fake_speech_recognition(monkeypatch, raises="other")
    assert "Voice input failed" in transcribe_audio(b"x", "en-US")[1]


def test_transcribe_with_no_audio_or_no_package(monkeypatch):
    install_fake_speech_recognition(monkeypatch)
    assert "No audio" in transcribe_audio(b"", "en-US")[1]
    monkeypatch.setitem(sys.modules, "speech_recognition", None)  # simulates "not installed"
    assert transcribe_audio(b"RIFFdata", "en-US") == ("", INSTALL_HINT)


def test_synthesize_speech_returns_mp3_bytes(monkeypatch):
    module = types.ModuleType("gtts")
    spoken = {}

    class FakeGTTS:
        def __init__(self, text, lang="en"):
            spoken["text"], spoken["lang"] = text, lang

        def write_to_fp(self, fp):
            fp.write(b"MP3DATA")

    module.gTTS = FakeGTTS
    monkeypatch.setitem(sys.modules, "gtts", module)
    assert synthesize_speech("**Hello** career guide") == b"MP3DATA"
    assert spoken == {"text": "Hello career guide", "lang": "en"}


def test_synthesize_speech_fails_politely(monkeypatch):
    monkeypatch.setitem(sys.modules, "gtts", None)  # simulates "not installed"
    assert synthesize_speech("Hello") is None
    assert synthesize_speech("") is None
