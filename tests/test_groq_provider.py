"""
tests/test_groq_provider.py
---------------------------
Tests for the optional Groq provider (OpenAI-compatible chat completions). The real service is
never called: urlopen is replaced by a fake that records the request and returns prepared data.
"""

import io
import json
from urllib import error

import pytest

from chatbot import llm
from tests.test_llm import install_fake_urlopen


def groq_answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (llm.PROVIDER_ENV, llm.MODEL_ENV, llm.GROQ_MODEL_ENV, llm.API_KEY_ENV, llm.GROQ_KEY_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "_read_dotenv", lambda *a, **k: {})
    monkeypatch.setattr(llm, "_read_streamlit_secret", lambda key: None)


def test_groq_is_a_supported_provider_with_default_model(monkeypatch):
    assert "groq" in llm.SUPPORTED_PROVIDERS
    monkeypatch.setenv(llm.PROVIDER_ENV, "groq")
    assert llm.get_llm_config() == ("groq", llm.DEFAULT_GROQ_MODEL)
    monkeypatch.setenv(llm.GROQ_MODEL_ENV, "some/future-model")
    assert llm.get_llm_config() == ("groq", "some/future-model")


def test_api_key_follows_the_selected_provider(monkeypatch):
    monkeypatch.setenv(llm.API_KEY_ENV, "gemini-key")
    monkeypatch.setenv(llm.GROQ_KEY_ENV, "groq-key")
    assert llm.get_api_key() == "gemini-key"
    monkeypatch.setenv(llm.PROVIDER_ENV, "groq")
    assert llm.get_api_key() == "groq-key"


def test_groq_without_a_key_is_reported_not_faked(monkeypatch):
    monkeypatch.setenv(llm.PROVIDER_ENV, "groq")
    assert llm.get_api_key() is None
    answer, problem = llm.ask_llm("hello career", [], "DATA", "", provider="groq")
    assert answer is None and "Groq" in problem


def test_groq_request_has_bearer_key_system_prompt_history_and_data(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, groq_answer("Here is your plan"))
    history = [("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(20)]
    answer, problem = llm.ask_llm("Which university for AI?", history, "DATA: ai guide", "gsk_test", "auto", provider="groq")
    assert (answer, problem) == ("Here is your plan", None)
    req = sent[0]
    assert req.full_url == llm.GROQ_API_URL
    assert req.get_header("Authorization") == "Bearer gsk_test"
    assert req.get_header("User-agent") == llm.USER_AGENT
    payload = json.loads(req.data.decode("utf-8"))
    assert payload["model"] == llm.DEFAULT_GROQ_MODEL
    messages = payload["messages"]
    assert messages[0]["role"] == "system" and "CareerCompass" in messages[0]["content"]
    assert len(messages) == 1 + llm.MAX_HISTORY_MESSAGES + 1
    assert payload["reasoning_effort"] == "low"  # default model is a gpt-oss reasoning model
    assert messages[1]["content"] == "m8" and {m["role"] for m in messages} == {"system", "user", "assistant"}
    assert "Which university for AI?" in messages[-1]["content"] and "DATA: ai guide" in messages[-1]["content"]


def test_groq_failures_give_friendly_messages_without_the_key(monkeypatch):
    for code, expected in ((401, "rejected"), (429, "busy"), (404, "not found")):
        body = json.dumps({"error": {"message": "details gsk_secret"}}).encode("utf-8")
        exc = error.HTTPError("https://x.test", code, "err", {}, io.BytesIO(body))
        install_fake_urlopen(monkeypatch, raises=exc)
        answer, problem = llm.ask_llm("career?", [], "DATA", "gsk_secret", provider="groq")
        assert answer is None and "Groq" in problem and expected in problem
        assert "gsk_secret" not in problem
    install_fake_urlopen(monkeypatch, raises=error.URLError("offline"))
    assert "internet" in llm.ask_llm("career?", [], "DATA", "k", provider="groq")[1].lower()


@pytest.mark.parametrize("bad", [{"choices": []}, {"choices": [{"message": {"content": "  "}}]}, {"unexpected": 1}, ["not", "a", "dict"]])
def test_groq_invalid_or_empty_responses_are_handled(monkeypatch, bad):
    install_fake_urlopen(monkeypatch, bad)
    answer, problem = llm.ask_llm("career?", [], "DATA", "k", provider="groq")
    assert answer is None and problem


def test_groq_still_validates_the_input(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, groq_answer("x"))
    answer, problem = llm.ask_llm("x" * (llm.MAX_INPUT_CHARS + 1), [], "DATA", "k", provider="groq")
    assert answer is None and "too long" in problem.lower() and sent == []


def test_groq_default_model_is_not_one_of_the_retired_llama_models():
    assert "llama" not in llm.DEFAULT_GROQ_MODEL
    assert llm.DEFAULT_GROQ_MODEL in llm.GROQ_MODELS and len(llm.GROQ_MODELS) >= 2


def test_groq_model_from_configuration_is_sent_as_is(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, groq_answer("ok"))
    llm.ask_llm("career?", [], "DATA", "k", "some/future-model", provider="groq")
    payload = json.loads(sent[0].data.decode("utf-8"))
    assert payload["model"] == "some/future-model" and "reasoning_effort" not in payload


def test_groq_tries_the_next_model_when_the_first_is_not_found(monkeypatch):
    requested = []

    def fake_urlopen(req, timeout=None):
        model = json.loads(req.data.decode("utf-8"))["model"]
        requested.append(model)
        if model == "retired/model":
            body = io.BytesIO(json.dumps({"error": {"message": "model not found"}}).encode("utf-8"))
            raise error.HTTPError(req.full_url, 404, "Not Found", {}, body)
        from tests.test_llm import FakeResponse

        return FakeResponse(groq_answer("fallback worked"))

    monkeypatch.setattr(llm.request, "urlopen", fake_urlopen)
    answer, problem = llm.ask_llm("career?", [], "DATA", "k", "retired/model", provider="groq")
    assert (answer, problem) == ("fallback worked", None)
    assert requested[0] == "retired/model" and requested[1] == llm.DEFAULT_GROQ_MODEL


def test_groq_reports_not_found_when_every_model_is_missing(monkeypatch):
    sent = install_fake_urlopen(monkeypatch, raises=error.HTTPError("u", 404, "nf", {}, io.BytesIO(b"{}")))
    answer, problem = llm.ask_llm("career?", [], "DATA", "k", provider="groq")
    assert answer is None and "not found" in problem and len(sent) == len(llm.GROQ_MODELS)
