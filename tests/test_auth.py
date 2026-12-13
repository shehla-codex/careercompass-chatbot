"""
tests/test_auth.py
------------------
Tests for the local accounts in ``chatbot/auth.py`` (all files go to a temporary folder).
"""

import json

import pytest

from chatbot.auth import DATA_DIR_ENV, GUEST_NAME, AuthStore, data_dir, normalize_username


def make_store(tmp_path):
    store = AuthStore(tmp_path)
    store.ITERATIONS = 1000  # fast for tests (the real value is 200,000)
    return store


def test_register_then_login_with_the_same_password(tmp_path):
    store = make_store(tmp_path)
    ok, message = store.register("Shehla", "secret123")
    assert ok is True and "Welcome" in message
    assert store.verify("shehla", "secret123") is True


def test_usernames_are_not_case_sensitive(tmp_path):
    store = make_store(tmp_path)
    store.register("Ayesha_K", "secret123")
    assert store.verify("AYESHA_k", "secret123") is True
    assert store.exists("  ayesha_k ")
    assert normalize_username("  AbC ") == "abc"


def test_wrong_password_unknown_user_and_empty_password_are_rejected(tmp_path):
    store = make_store(tmp_path)
    store.register("sara", "secret123")
    assert store.verify("sara", "wrong-password") is False
    assert store.verify("nobody", "secret123") is False
    assert store.verify("sara", "") is False
    assert store.verify("", "secret123") is False


@pytest.mark.parametrize("bad_name", ["ab", "a" * 21, "has space", "bad-name", "ünï", "", "name!"])
def test_invalid_usernames_are_refused(tmp_path, bad_name):
    ok, message = make_store(tmp_path).register(bad_name, "secret123")
    assert ok is False and "Username" in message


def test_short_password_is_refused(tmp_path):
    ok, message = make_store(tmp_path).register("sara", "12345")
    assert ok is False and "at least 6" in message


def test_duplicate_and_guest_usernames_are_refused(tmp_path):
    store = make_store(tmp_path)
    assert store.register("sara", "secret123")[0] is True
    ok, message = store.register("SARA", "another123")
    assert ok is False and "already taken" in message
    assert store.register(GUEST_NAME, "secret123")[0] is False


def test_password_is_never_stored_in_the_file(tmp_path):
    store = make_store(tmp_path)
    store.register("sara", "my-secret-pass")
    text = (tmp_path / "users.json").read_text(encoding="utf-8")
    assert "my-secret-pass" not in text
    record = json.loads(text)["users"]["sara"]
    assert len(record["salt"]) == 32 and len(record["hash"]) == 64


def test_two_students_with_the_same_password_get_different_hashes(tmp_path):
    store = make_store(tmp_path)
    store.register("sara", "same-password")
    store.register("zara", "same-password")
    assert store.users["sara"]["hash"] != store.users["zara"]["hash"]


def test_accounts_survive_a_restart(tmp_path):
    make_store(tmp_path).register("sara", "secret123")
    again = make_store(tmp_path)
    assert again.verify("sara", "secret123") is True


def test_damaged_users_file_starts_empty(tmp_path):
    (tmp_path / "users.json").write_text("{ not json", encoding="utf-8")
    assert make_store(tmp_path).users == {}
    (tmp_path / "users.json").write_text(json.dumps({"users": ["wrong"]}), encoding="utf-8")
    assert make_store(tmp_path).users == {}


def test_each_student_has_a_separate_data_file(tmp_path):
    store = make_store(tmp_path)
    assert store.user_data_path("Sara") == tmp_path / "users" / "sara.json"
    assert store.user_data_path(GUEST_NAME) == tmp_path / "users" / "guest.json"
    assert store.user_data_path("sara") != store.user_data_path("zara")


def test_dangerous_usernames_cannot_escape_the_data_folder(tmp_path):
    store = make_store(tmp_path)
    for bad in ("../secret", "..\\secret", "a/b", ""):
        with pytest.raises(ValueError):
            store.user_data_path(bad)


def test_environment_variable_chooses_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "custom"))
    assert data_dir() == tmp_path / "custom"
    assert AuthStore().path == tmp_path / "custom" / "users.json"
