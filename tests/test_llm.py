"""
tests/test_llm.py
-----------------
Tests for the optional Smart mode (chatbot/llm.py). The real Gemini service is never called:
a fake ``urlopen`` returns prepared answers, so the tests run offline.
"""

import io
import json
from urllib import error, request

from chatbot import llm
from chatbot.memory import ConversationMemory


class FakeResponse:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def install_fake_urlopen(monkeypatch, payload=None, raises=None):
    """Replace urllib's urlopen; the list collects every request that would have been sent."""
    sent = []

    def fake_urlopen(req, timeout=None):
        sent.append(req)
        if raises is not None:
            raise raises
        return FakeResponse(payload)

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    return sent


def gemini_answer(text):
    return {"candidates": [{"content": {"parts": [{"text": text}]}}]}


def http_error(code, message="boom"):
    body = io.BytesIO(json.dumps({"error": {"message": message}}).encode("utf-8"))
    return error.HTTPError("https://example.com", code, "err", {}, body)


def test_api_key_prefers_the_environment_variable(monkeypatch):
    monkeypatch.setenv(llm.API_KEY_ENV, "env-key")
    assert llm.get_api_key("saved-key") == "env-key"
    monkeypatch.setenv(llm.API_KEY_ENV, "")
    assert llm.get_api_key("  saved-key  ") == "saved-key"
    assert llm.get_api_key(None) is None
    assert llm.get_api_key("   ") is None


def test_context_for_a_named_career_contains_its_facts():
    memory = ConversationMemory()
    context = llm.build_context("Tell me about Software Engineer", memory)
    assert "Software Engineer" in context
    assert "salary_range_pkr" in context and "roadmap_steps" in context
    assert "Disclaimer" in context


def test_context_for_a_field_includes_its_careers():
    context = llm.build_context("tell me about civil engineering", ConversationMemory())
    assert "Structural Engineer" in context


def test_context_falls_back_to_the_career_being_discussed():
    memory = ConversationMemory()
    memory.update_context(career_id="software-engineer", field="Computer Science/IT/AI", intent="career_info")
    context = llm.build_context("and what about the salary", memory)
    assert "Software Engineer" in context


def test_context_without_any_career_is_a_catalogue_of_all_careers():
    context = llm.build_context("hello there", ConversationMemory())
    assert "Catalogue" in context
    assert "Software Engineer" in context and "Litigation Lawyer" in context


def test_context_is_limited_to_a_few_careers():
    memory = ConversationMemory()
    assert len(llm.select_context_careers("tell me about civil engineering", memory)) <= llm.MAX_CONTEXT_CAREERS


def test_ask_llm_sends_the_key_the_model_the_rules_and_the_data(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, gemini_answer("Here is your answer"))
    text, problem = llm.ask_llm("How much does a doctor earn?", [], "DATA: doctor", "secret-key", "gemini-test")
    assert (text, problem) == ("Here is your answer", None)
    req = sent[0]
    assert "models/gemini-test:generateContent" in req.full_url
    assert req.get_header("X-goog-api-key") == "secret-key"
    payload = json.loads(req.data.decode("utf-8"))
    assert "CareerCompass" in payload["system_instruction"]["parts"][0]["text"]
    last = payload["contents"][-1]
    assert last["role"] == "user"
    assert "How much does a doctor earn?" in last["parts"][0]["text"]
    assert "DATA: doctor" in last["parts"][0]["text"]


def test_ask_llm_sends_only_the_recent_history_with_gemini_role_names(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, gemini_answer("ok"))
    history = [("user" if i % 2 == 0 else "assistant", f"message {i}") for i in range(16)]
    llm.ask_llm("next question", history, "DATA", "k")
    contents = json.loads(sent[0].data.decode("utf-8"))["contents"]
    assert len(contents) == llm.MAX_HISTORY_MESSAGES + 1
    assert contents[0]["parts"][0]["text"] == "message 4"
    assert {item["role"] for item in contents} == {"user", "model"}


def test_ask_llm_joins_several_answer_parts(monkeypatch):
    install_fake_urlopen(monkeypatch, {"candidates": [{"content": {"parts": [{"text": "Part one. "}, {"text": "Part two."}]}}]})
    assert llm.ask_llm("q", [], "DATA", "k") == ("Part one. Part two.", None)


def test_each_kind_of_failure_gives_a_friendly_message(monkeypatch):
    install_fake_urlopen(monkeypatch, raises=http_error(403))
    assert "key was rejected" in llm.ask_llm("q", [], "DATA", "bad")[1]
    install_fake_urlopen(monkeypatch, raises=http_error(429))
    assert "quota" in llm.ask_llm("q", [], "DATA", "k")[1]
    install_fake_urlopen(monkeypatch, raises=http_error(404))
    assert "model was not found" in llm.ask_llm("q", [], "DATA", "k")[1]
    install_fake_urlopen(monkeypatch, raises=http_error(500, "server broke"))
    assert "500" in llm.ask_llm("q", [], "DATA", "k")[1]
    install_fake_urlopen(monkeypatch, raises=error.URLError("no network"))
    assert "internet" in llm.ask_llm("q", [], "DATA", "k")[1]
    install_fake_urlopen(monkeypatch, raises=TimeoutError())
    assert "internet" in llm.ask_llm("q", [], "DATA", "k")[1]


def test_blocked_or_empty_answers_are_reported(monkeypatch):
    install_fake_urlopen(monkeypatch, {"promptFeedback": {"blockReason": "SAFETY"}})
    assert llm.ask_llm("q", [], "DATA", "k")[0] is None
    install_fake_urlopen(monkeypatch, {"candidates": []})
    assert "empty" in llm.ask_llm("q", [], "DATA", "k")[1]


def test_pick_model_chooses_the_newest_stable_flash_model(monkeypatch):
    models = {"models": [
        {"name": "models/gemini-1.5-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.0-flash-preview", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
    ]}
    install_fake_urlopen(monkeypatch, models)
    assert llm.list_models("k")[0] == "gemini-1.5-flash"
    assert "embedding-001" not in llm.list_models("k")
    assert llm.pick_model("k") == "gemini-2.5-flash"


def test_pick_model_uses_a_preview_model_only_when_nothing_else_exists(monkeypatch):
    only_preview = {"models": [
        {"name": "models/gemini-3.0-flash-preview", "supportedGenerationMethods": ["generateContent"]},
    ]}
    install_fake_urlopen(monkeypatch, only_preview)
    assert llm.pick_model("k") == "gemini-3.0-flash-preview"
    both = {"models": only_preview["models"] + [
        {"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
    ]}
    install_fake_urlopen(monkeypatch, both)
    assert llm.pick_model("k") == "gemini-2.0-flash"


def test_pick_model_falls_back_to_the_default_when_the_list_fails(monkeypatch):
    install_fake_urlopen(monkeypatch, raises=error.URLError("offline"))
    assert llm.pick_model("k") == llm.DEFAULT_MODEL
    install_fake_urlopen(monkeypatch, {"models": []})
    assert llm.pick_model("k") == llm.DEFAULT_MODEL


def test_system_prompt_keeps_the_answers_honest_and_on_topic():
    prompt = llm.SYSTEM_PROMPT
    assert "Roman Urdu" in prompt and "verify" in prompt and "Never invent" in prompt


def test_semantic_rag_retrieves_for_natural_and_varied_questions():
    mem = ConversationMemory()
    ai_ctx = llm.build_context("Explain Artificial Intelligence in simple language", mem)
    assert "AI / Machine Learning Engineer" in ai_ctx

    cyber_ctx = llm.build_context("What is the future of Cybersecurity in Pakistan?", mem)
    assert "Cybersecurity Analyst" in cyber_ctx

    rephrased_ctx = llm.build_context("How much pay can an ML developer get locally?", mem)
    assert "AI / Machine Learning Engineer" in rephrased_ctx


def test_followup_history_retrieves_related_careers():
    mem = ConversationMemory()
    history = [
        ("user", "I am interested in Artificial Intelligence."),
        ("assistant", "Which area of AI interests you?"),
    ]
    ctx = llm.build_context("Machine Learning", mem, history=history)
    assert "AI / Machine Learning Engineer" in ctx


def test_assessment_context_is_included_in_rag_prompt():
    mem = ConversationMemory()
    assessment = {
        "results": [{"career_id": "ai-ml-engineer", "name": "AI / Machine Learning Engineer", "field": "Computer Science/IT/AI", "match_percentage": 68.5}],
        "answers": {"subjects": "Mathematics, Computer Science or Physics", "location": "In Pakistan"},
        "strengths": ["coding", "logic"],
        "weaknesses": ["Model Deployment & MLOps"],
        "skills": ["Python"],
    }
    ctx = llm.build_context("Which career should I focus on?", mem, assessment=assessment)
    assert "AI / Machine Learning Engineer" in ctx
    assert "Mathematics, Computer Science or Physics" in ctx
    assert "Model Deployment & MLOps" in ctx
    assert "Python" in ctx


def test_missing_api_key_and_invalid_json_responses_are_safe(monkeypatch):
    monkeypatch.setenv(llm.API_KEY_ENV, "")
    assert llm.get_api_key(None) is None
    ans, err = llm.ask_llm("Tell me about AI", [], "DATA", "")
    assert ans is None and "No Gemini API key" in err

    class RawBadResponse:
        def __init__(self, raw_bytes):
            self._raw = raw_bytes
        def read(self):
            return self._raw
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    monkeypatch.setattr(request, "urlopen", lambda req, timeout=None: RawBadResponse(b"{not valid json"))
    ans, err = llm.ask_llm("q", [], "DATA", "SECRET_KEY_ABC")
    assert ans is None and "unexpected response" in err.lower()
    assert "SECRET_KEY_ABC" not in err

    monkeypatch.setattr(request, "urlopen", lambda req, timeout=None: RawBadResponse(b'["unexpected_list"]'))
    ans, err = llm.ask_llm("q", [], "DATA", "SECRET_KEY_ABC")
    assert ans is None and "unexpected response" in err.lower()


def test_error_messages_never_leak_api_key(monkeypatch):
    secret = "AIzaTestSecretKey999"
    install_fake_urlopen(monkeypatch, raises=RuntimeError(f"failed with {secret}"))
    ans, err = llm.ask_llm("q", [], "DATA", secret)
    assert ans is None
    assert secret not in err


def test_provider_and_model_configuration(monkeypatch):
    monkeypatch.setenv(llm.PROVIDER_ENV, "gemini")
    monkeypatch.setenv(llm.MODEL_ENV, "gemini-2.5-pro")
    assert llm.get_llm_config() == ("gemini", "gemini-2.5-pro")

    ans, err = llm.ask_llm("q", [], "DATA", "k", provider="unknown_llm")
    assert ans is None and "Unsupported LLM provider" in err


def test_input_validation_and_rate_limiter():
    assert llm.validate_user_input("   ")[0] is None
    assert "too long" in llm.validate_user_input("x" * (llm.MAX_INPUT_CHARS + 5))[1].lower()
    assert llm.validate_user_input("  hello  ") == ("hello", None)

    timestamps: list[float] = []
    for i in range(llm.MAX_REQUESTS_PER_MINUTE):
        ok, timestamps, err = llm.check_rate_limit(timestamps, now=100.0 + i * 0.1)
        assert ok is True and err is None
    ok, timestamps, err = llm.check_rate_limit(timestamps, now=105.0)
    assert ok is False and "Rate limit" in err


def test_rejected_key_message_shows_googles_reason_but_never_the_key():
    body = json.dumps({"error": {"message": "bad credentials secret-key-xyz"}}).encode("utf-8")
    exc = error.HTTPError("https://example.test", 401, "Unauthorized", {}, io.BytesIO(body))
    message = llm._error_message(exc, "secret-key-xyz")
    assert "rejected" in message and "bad credentials" in message
    assert "secret-key-xyz" not in message
