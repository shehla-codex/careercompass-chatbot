"""
tests/test_app.py
-----------------
Smoke tests for the Streamlit page (app.py) using Streamlit's built-in AppTest runner.
They open the page, type a message and click a button, exactly like a user would.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def make_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=60)


def test_app_loads_without_errors_and_starts_with_the_welcome_message():
    at = make_app().run()
    assert not at.exception
    messages = at.session_state["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"


def test_typing_a_question_adds_the_question_and_a_reply():
    at = make_app().run()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    assert not at.exception
    messages = at.session_state["messages"]
    assert len(messages) == 3
    assert messages[1]["role"] == "user"
    assert "Software Engineer" in messages[-1]["content"]


def test_quiz_button_starts_the_career_quiz():
    at = make_app().run()
    quiz_button = [button for button in at.button if button.key == "btn_quiz"][0]
    quiz_button.click().run()
    assert not at.exception
    assert "Question 1/" in at.session_state["messages"][-1]["content"]
