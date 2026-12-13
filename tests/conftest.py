"""
tests/conftest.py
-----------------
Makes every test independent from the developer's own configuration: the local .env file and any
LLM environment variables are ignored, so tests behave the same on every machine.
"""

import pytest


@pytest.fixture(autouse=True)
def isolate_llm_configuration(monkeypatch):
    from chatbot import llm

    for name in (
        llm.PROVIDER_ENV, llm.MODEL_ENV, llm.GROQ_MODEL_ENV, llm.API_KEY_ENV, llm.GROQ_KEY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "_read_dotenv", lambda *args, **kwargs: {})
    monkeypatch.setattr(llm, "_read_streamlit_secret", lambda key: None)
