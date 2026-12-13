"""
tests/test_app.py
-----------------
Smoke tests for the Streamlit application (app.py) using Streamlit's AppTest runner.
All data is written to a temporary directory via CAREERCOMPASS_DATA_DIR.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from chatbot import llm  # noqa: E402

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CAREERCOMPASS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    return tmp_path


def make_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=60)


def click(at: AppTest, key: str) -> AppTest:
    matches = [button for button in at.button if button.key == key]
    assert matches, f"Button with key={key!r} not found"
    return matches[0].click().run()


def guest_app() -> AppTest:
    """The app after pressing 'Continue as guest' (lands on Dashboard)."""
    return click(make_app().run(), "btn_guest")


def guest_chat_app() -> AppTest:
    """The app after logging in as guest and opening AI Career Assistant."""
    return click(guest_app(), "nav_chat")


def user_file(data_dir: Path, name: str = "guest") -> Path:
    return data_dir / "users" / f"{name}.json"


# ------------------------------------------------------------------------ login
def test_login_page_is_shown_first(data_dir):
    at = make_app().run()
    assert not at.exception
    assert "user" not in at.session_state
    keys = {button.key for button in at.button}
    assert {"btn_login", "btn_signup", "btn_guest"} <= keys


def test_wrong_password_shows_an_error_and_stays_on_the_login_page(data_dir):
    at = make_app().run()
    at.text_input(key="login_user").set_value("nobody")
    at.text_input(key="login_password").set_value("wrong-password")
    at = click(at, "btn_login")
    assert any("Wrong username" in error.value for error in at.error)
    assert "user" not in at.session_state


def test_sign_up_creates_an_account_and_logs_in(data_dir):
    at = make_app().run()
    at.text_input(key="signup_user").set_value("Sara_K")
    at.text_input(key="signup_password").set_value("secret123")
    at.text_input(key="signup_confirm").set_value("secret123")
    at = click(at, "btn_signup")
    assert not at.exception
    assert at.session_state["user"] == "sara_k"
    saved = json.loads((data_dir / "users.json").read_text(encoding="utf-8"))
    assert "sara_k" in saved["users"] and "secret123" not in json.dumps(saved)


def test_sign_up_with_different_passwords_is_refused(data_dir):
    at = make_app().run()
    at.text_input(key="signup_user").set_value("sara_k")
    at.text_input(key="signup_password").set_value("secret123")
    at.text_input(key="signup_confirm").set_value("other456")
    at = click(at, "btn_signup")
    assert any("do not match" in error.value for error in at.error)
    assert "user" not in at.session_state


def test_logout_returns_to_the_login_page(data_dir):
    at = click(guest_app(), "btn_logout")
    assert not at.exception
    assert "user" not in at.session_state
    assert "btn_login" in {button.key for button in at.button}


# ----------------------------------------------------------- dashboard & pages
def test_guest_lands_on_dashboard_with_welcome_message(data_dir):
    at = guest_app()
    assert not at.exception
    assert at.session_state["page"] == "dashboard"
    messages = at.session_state["messages"]
    assert len(messages) == 1 and messages[0]["role"] == "assistant"


def test_every_page_in_the_sidebar_opens_without_errors(data_dir):
    at = guest_app()
    pages = (
        "assessment",
        "chat",
        "roadmap",
        "explore",
        "universities",
        "compare",
        "saved",
        "settings",
        "dashboard",
    )
    for page in pages:
        at = click(at, f"nav_{page}")
        assert not at.exception
        assert at.session_state["page"] == page


def test_dashboard_ask_anything_opens_chat_and_answers(data_dir):
    at = guest_app()
    at.text_input(key="dash_ask_input").set_value("Tell me about Software Engineer")
    at.button(key="FormSubmitter:dash_ask_form-Ask AI →").click().run()
    assert not at.exception
    assert at.session_state["page"] == "chat"
    assert "Software Engineer" in at.session_state["messages"][-1]["content"]


# ------------------------------------------------------------------------- chat
def test_typing_a_question_adds_a_reply_and_saves_the_chat(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    assert not at.exception
    messages = at.session_state["messages"]
    assert len(messages) == 3 and "Software Engineer" in messages[-1]["content"]
    saved = json.loads(user_file(data_dir).read_text(encoding="utf-8"))
    assert len(saved["chats"]) == 1
    assert saved["chats"][0]["memory"]["last_career_id"] == "software-engineer"


def test_clear_chat_resets_current_messages(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    assert len(at.session_state["messages"]) == 3
    at = click(at, "btn_clear_chat")
    assert not at.exception
    assert len(at.session_state["messages"]) == 1


def test_saved_page_lists_the_saved_chat_and_can_reopen_it(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    at = click(at, "btn_new_chat")
    assert len(at.session_state["messages"]) == 1
    at = click(at, "nav_saved")
    open_buttons = [button for button in at.button if (button.key or "").startswith("open_")]
    assert len(open_buttons) == 1
    open_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["page"] == "chat"
    assert len(at.session_state["messages"]) == 3
    assert at.session_state["manager"].memory.last_career_id == "software-engineer"


def test_each_student_sees_only_their_own_history(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    at = click(at, "btn_logout")
    at.text_input(key="signup_user").set_value("sara_k")
    at.text_input(key="signup_password").set_value("secret123")
    at.text_input(key="signup_confirm").set_value("secret123")
    at = click(at, "btn_signup")
    assert at.session_state["store"].list_chats() == []


def test_theme_button_switches_to_dark_and_remembers_it(data_dir):
    at = click(guest_app(), "theme_toggle")
    assert not at.exception
    assert json.loads(user_file(data_dir).read_text(encoding="utf-8"))["settings"]["theme"] == "dark"
    again = guest_app()
    assert again.session_state["store"].get_setting("theme") == "dark"


def test_favorite_button_saves_the_career(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    at = click(at, "btn_fav")
    assert json.loads(user_file(data_dir).read_text(encoding="utf-8"))["favorites"] == ["software-engineer"]


def test_assessment_page_starts_the_career_quiz(data_dir):
    at = click(guest_app(), "nav_assessment")
    at = click(at, "btn_start_ui_quiz")
    assert not at.exception
    assert at.session_state["ui_quiz"].active is True


# ------------------------------------------------------------------- smart mode
def test_smart_mode_uses_the_language_model_only_when_a_key_is_saved(data_dir, monkeypatch):
    asked = []

    def fake_ask(question, history, context, key, model="m", timeout=30, provider="gemini"):
        asked.append((question, key))
        return "SMART ANSWER", None

    monkeypatch.setattr(llm, "ask_llm", fake_ask)
    monkeypatch.setattr(llm, "pick_model", lambda key, timeout=10: "gemini-test")
    at = guest_chat_app()
    at.session_state["store"].set_setting("smart_mode", True)
    at.chat_input[0].set_value("Tell me about Software Engineer").run()
    assert asked == [] and "SMART" not in at.session_state["messages"][-1]["content"]
    at.session_state["store"].set_setting("llm_api_key", "KEY123")
    at.chat_input[0].set_value("what should I study after FSc?").run()
    assert not at.exception
    assert asked == [("what should I study after FSc?", "KEY123")]
    assert at.session_state["messages"][-1]["content"] == "SMART ANSWER"


def test_retry_recovers_after_transient_api_failure(data_dir, monkeypatch):
    calls = {"n": 0}

    def flaky_ask(question, history, context, key, model="m", timeout=30, provider="gemini"):
        calls["n"] += 1
        if calls["n"] == 1:
            return None, "Gemini is busy or the free quota is used up."
        return "RECOVERED AI RESPONSE", None

    monkeypatch.setattr(llm, "ask_llm", flaky_ask)
    monkeypatch.setattr(llm, "pick_model", lambda key, timeout=10: "gemini-test")
    at = guest_chat_app()
    at.session_state["store"].set_setting("llm_api_key", "KEY123")
    at.chat_input[0].set_value("Explain Artificial Intelligence simply").run()
    assert not at.exception
    assert "busy" in at.session_state["messages"][-1]["meta"]["note"]

    retry_buttons = [b for b in at.button if (b.key or "").startswith("retry_")]
    assert len(retry_buttons) == 1
    retry_buttons[0].click().run()
    assert not at.exception
    assert at.session_state["messages"][-1]["content"] == "RECOVERED AI RESPONSE"


def test_input_validation_rejects_oversized_prompt(data_dir):
    at = guest_chat_app()
    at.chat_input[0].set_value("a" * (llm.MAX_INPUT_CHARS + 50)).run()
    assert not at.exception
    assert any("too long" in w.value.lower() for w in at.warning)


def test_completed_assessment_feeds_ai_context(data_dir, monkeypatch):
    captured = []

    def fake_ask(question, history, context, key, model="m", timeout=30, provider="gemini"):
        captured.append(context)
        return "PERSONALIZED AI ADVICE", None

    monkeypatch.setattr(llm, "ask_llm", fake_ask)
    monkeypatch.setattr(llm, "pick_model", lambda key, timeout=10: "gemini-test")
    at = click(guest_app(), "nav_assessment")
    at = click(at, "btn_start_ui_quiz")
    for _ in range(7):
        at = click(at, f"ui_q_{at.session_state['ui_quiz'].index}_1")
    at.text_input[0].set_value("python, sql").run()
    at.button(key="FormSubmitter:ui_quiz_skills_form-Finish Quiz & View Matches").click().run()
    assert not at.exception
    assert at.session_state["store"].get_assessment().get("results")

    at = click(at, "nav_chat")
    at.session_state["store"].set_setting("llm_api_key", "KEY123")
    at.chat_input[0].set_value("What skills should I learn next?").run()
    assert not at.exception
    assert captured and "Submitted Assessment Top Matches" in captured[-1]


def test_universities_page_shows_field_guide_for_every_field(data_dir):
    from chatbot.field_guides import CAREER_FIELD_TO_GUIDES, FIELD_GUIDES
    from chatbot.matcher import get_all_fields

    at = click(guest_app(), "nav_universities")
    assert not at.exception
    for field in get_all_fields():
        at = at.selectbox(key="uni_field_select").set_value(field).run()
        assert not at.exception, field
        page = " ".join(m.value for m in at.markdown)
        first_guide = FIELD_GUIDES[CAREER_FIELD_TO_GUIDES[field][0]]
        assert first_guide["universities"][0]["name"] in page, field
        assert "Roadmap" in page
