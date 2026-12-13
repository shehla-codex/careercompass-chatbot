"""
tests/test_storage.py
---------------------
Tests for the saved chat history, favorites, settings and remembered profile
in ``chatbot/storage.py`` (everything is written to a temporary file).
"""

import json
from datetime import datetime

from chatbot.memory import ConversationMemory
from chatbot.storage import ENV_PATH_VARIABLE, UserStore, restore_memory, snapshot_memory


def make_store(tmp_path):
    return UserStore(tmp_path / "user_data.json")


def sample_messages(first="Tell me about Software Engineer"):
    return [
        {"role": "assistant", "content": "Welcome", "meta": None},
        {"role": "user", "content": first, "meta": None},
        {"role": "assistant", "content": "Here is the answer", "meta": {"intent": "career_info", "confidence": 0.8}},
    ]


def snapshot(career_id="software-engineer"):
    return {"last_career_id": career_id, "last_field": "Computer Science/IT/AI", "last_intent": "career_info",
            "user_skills": ["SQL & Databases"], "user_interests": ["coding"], "quiz_answers": {}, "history": []}


def test_new_store_has_defaults_and_does_not_create_a_file(tmp_path):
    store = make_store(tmp_path)
    assert store.get_setting("theme") == "light"
    assert store.list_chats() == []
    assert store.favorites() == [] and store.explored() == []
    assert not (tmp_path / "user_data.json").exists()


def test_environment_variable_chooses_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_PATH_VARIABLE, str(tmp_path / "from_env.json"))
    store = UserStore()
    store.set_setting("theme", "dark")
    assert (tmp_path / "from_env.json").exists()


def test_everything_survives_a_restart(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("c1", sample_messages(), snapshot())
    store.toggle_favorite("data-scientist")
    store.add_explored("software-engineer")
    store.set_setting("theme", "dark")
    store.update_profile(["Python"], ["coding"])

    again = make_store(tmp_path)
    assert again.get_chat("c1")["messages"][1]["content"] == "Tell me about Software Engineer"
    assert again.favorites() == ["data-scientist"]
    assert again.explored() == ["software-engineer"]
    assert again.get_setting("theme") == "dark"
    assert again.profile() == {"skills": ["Python"], "interests": ["coding"]}


def test_damaged_or_wrong_file_starts_a_fresh_profile(tmp_path):
    path = tmp_path / "user_data.json"
    path.write_text("{ this is not json", encoding="utf-8")
    assert make_store(tmp_path).list_chats() == []
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    assert make_store(tmp_path).get_setting("theme") == "light"
    path.write_text(json.dumps({"settings": {"theme": "dark"}, "chats": "oops"}), encoding="utf-8")
    store = make_store(tmp_path)
    assert store.get_setting("theme") == "dark" and store.list_chats() == []


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("c1", sample_messages(), snapshot())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["user_data.json"]


def test_chat_without_a_user_message_is_not_saved(tmp_path):
    store = make_store(tmp_path)
    assert store.save_chat("c1", [{"role": "assistant", "content": "Welcome", "meta": None}], snapshot()) is False
    assert store.list_chats() == []


def test_chat_title_comes_from_the_first_question_and_is_shortened(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("c1", sample_messages("x" * 100), snapshot())
    title = store.list_chats()[0]["title"]
    assert len(title) <= 45 and title.endswith("...")
    store.save_chat("c2", sample_messages("Short question"), snapshot())
    assert store.get_chat("c2")["title"] == "Short question"


def test_updating_a_chat_keeps_one_copy_and_the_original_creation_time(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("c1", sample_messages(), snapshot(), now=datetime(2026, 12, 1, 10, 0, 0))
    store.save_chat("c1", sample_messages() + [{"role": "user", "content": "salary?", "meta": None}],
                    snapshot(), now=datetime(2026, 12, 2, 9, 30, 0))
    assert len(store.list_chats()) == 1
    chat = store.get_chat("c1")
    assert chat["created"] == "2026-12-01T10:00:00"
    assert chat["updated"] == "2026-12-02T09:30:00"
    assert store.list_chats()[0]["message_count"] == 2


def test_chats_are_listed_newest_first(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("old", sample_messages("old one"), snapshot(), now=datetime(2026, 12, 1, 8, 0, 0))
    store.save_chat("new", sample_messages("new one"), snapshot(), now=datetime(2026, 12, 3, 8, 0, 0))
    store.save_chat("mid", sample_messages("mid one"), snapshot(), now=datetime(2026, 12, 2, 8, 0, 0))
    assert [c["id"] for c in store.list_chats()] == ["new", "mid", "old"]


def test_delete_and_clear_chats(tmp_path):
    store = make_store(tmp_path)
    store.save_chat("a", sample_messages(), snapshot())
    store.save_chat("b", sample_messages(), snapshot())
    assert store.delete_chat("a") is True
    assert store.delete_chat("a") is False
    assert [c["id"] for c in store.list_chats()] == ["b"]
    store.clear_chats()
    assert make_store(tmp_path).list_chats() == []


def test_new_chat_ids_are_unique():
    assert len({UserStore.new_chat_id() for _ in range(50)}) == 50


def test_favorites_toggle_on_and_off(tmp_path):
    store = make_store(tmp_path)
    assert store.toggle_favorite("law") is True and store.is_favorite("law")
    assert store.toggle_favorite("law") is False and not store.is_favorite("law")


def test_explored_careers_are_unique_and_none_is_ignored(tmp_path):
    store = make_store(tmp_path)
    for career in ("a", "b", "a", None, ""):
        store.add_explored(career)
    assert store.explored() == ["a", "b"]


def test_last_quiz_keeps_only_the_useful_keys(tmp_path):
    store = make_store(tmp_path)
    store.set_last_quiz([{"career_id": "x", "name": "X", "field": "F", "match_percentage": 40.5, "similarity": 0.4}])
    assert store.last_quiz() == [{"career_id": "x", "name": "X", "field": "F", "match_percentage": 40.5}]


def test_roadmap_progress_is_padded_and_truncated_to_the_number_of_steps(tmp_path):
    store = make_store(tmp_path)
    assert store.get_roadmap_done("x", 3) == [False, False, False]
    store.set_roadmap_done("x", [True, False, True, True])
    assert store.get_roadmap_done("x", 3) == [True, False, True]
    assert store.get_roadmap_done("x", 5) == [True, False, True, True, False]


def test_profile_merges_skills_without_duplicates(tmp_path):
    store = make_store(tmp_path)
    store.update_profile(["Python", "SQL"], ["coding"])
    store.update_profile(["SQL", "Git"], ["coding", "design"])
    assert store.profile() == {"skills": ["Python", "SQL", "Git"], "interests": ["coding", "design"]}


def test_memory_snapshot_and_restore_round_trip():
    memory = ConversationMemory()
    memory.update_context(career_id="software-engineer", field="Computer Science/IT/AI", intent="salary")
    memory.add_skills(["Python", "SQL"])
    memory.add_interests(["coding"])
    memory.quiz_answers["subjects"] = "Mathematics"
    memory.add_message("user", "Tell me about Software Engineer")
    memory.add_message("assistant", "Here you go")

    saved = json.loads(json.dumps(snapshot_memory(memory)))  # must be JSON friendly
    fresh = ConversationMemory()
    restore_memory(fresh, saved)

    assert fresh.last_career_id == "software-engineer"
    assert fresh.last_field == "Computer Science/IT/AI"
    assert fresh.last_intent == "salary"
    assert fresh.user_skills == ["Python", "SQL"]
    assert fresh.quiz_answers == {"subjects": "Mathematics"}
    assert [m["text"] for m in fresh.history] == ["Tell me about Software Engineer", "Here you go"]


def test_restore_replaces_whatever_the_memory_held_before():
    memory = ConversationMemory()
    memory.update_context(career_id="law", field="Law", intent="roadmap")
    memory.add_skills(["Old skill"])
    restore_memory(memory, snapshot("data-scientist"))
    assert memory.last_career_id == "data-scientist"
    assert "Old skill" not in memory.user_skills
