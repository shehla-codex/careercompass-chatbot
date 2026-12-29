"""
app.py
------
CareerCompass web interface (Streamlit) — Pastel Lavender SaaS Edition.

Sidebar navigation (9 pages reusing all existing backend modules):
    Dashboard, Career Assessment, AI Career Assistant, Career Roadmap,
    Explore Careers, Pakistan Universities, Career Comparison,
    Saved Career Plans, and Settings.

Run from the project folder with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html

import pandas as pd
import streamlit as st

from chatbot.auth import GUEST_NAME, AuthStore, normalize_username
from chatbot.conversation import ConversationManager
from chatbot.intents import IntentClassifier
from chatbot.nlp import build_vocabulary, correct_typos, normalize_roman_urdu, preprocess
from chatbot.training import run_training
from chatbot.field_guides import (
    CAREER_FIELD_TO_GUIDES,
    FEE_BANDS,
    FEE_DISCLAIMER,
    FIELD_GUIDES,
    FIELD_NAMES,
    SCHOLARSHIP_NOTE,
)
from chatbot.interview import MockInterview, build_feedback, load_interview_data, score_answer
from chatbot.llm import (
    SUPPORTED_MODELS,
    SUPPORTED_PROVIDERS,
    ask_llm,
    build_context,
    check_rate_limit,
    get_api_key,
    get_llm_config,
    pick_model,
    select_context_careers,
    validate_user_input,
)
from chatbot.matcher import (
    compare_careers,
    get_all_fields,
    get_career_by_id,
    get_careers_by_field,
    load_careers_bundle,
)
from chatbot.memory import ConversationMemory
from chatbot.quiz import CareerQuiz
from chatbot.storage import UserStore, restore_memory, snapshot_memory
from chatbot.ui_helpers import (
    NAV_ITEMS,
    QUICK_ACTIONS,
    WELCOME_MESSAGE,
    brand_html,
    confidence_label,
    dashboard_hero_html,
    explanation_rows,
    extract_pakistan_university_info,
    field_icon,
    field_overview_text,
    format_chat_time,
    hero_html,
    picks_html,
    progress_fraction,
    roadmap_ladder_html,
    stat_card_html,
    suggested_followups,
    theme_css,
    to_markdown,
    typing_indicator_html,
)
from chatbot.voice import LANGUAGES, clean_for_speech, synthesize_speech, transcribe_audio

MODE_INTENTS = {"career_quiz", "mock_interview"}

st.set_page_config(
    page_title="CareerCompass — AI Career Assistant",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------ state helpers
@st.cache_resource(show_spinner="Preparing AI Career Assistant...")
def get_classifier() -> IntentClassifier:
    """Train the intent classifier once and share it across sessions."""
    return IntentClassifier()


def new_manager(store: UserStore) -> ConversationManager:
    """Create a fresh conversation manager seeded with remembered profile and assessment context."""
    manager = ConversationManager(classifier=get_classifier(), memory=ConversationMemory())
    profile = store.profile()
    manager.memory.add_skills(profile["skills"])
    manager.memory.add_interests(profile["interests"])
    assessment = store.get_assessment()
    if assessment.get("answers"):
        manager.memory.quiz_answers.update(assessment["answers"])
    return manager


def save_quiz_assessment(quiz: CareerQuiz, results: list[dict], store: UserStore, manager: ConversationManager) -> None:
    """Persist Career Assessment results and sync strengths/weaknesses to AI memory."""
    store.set_last_quiz(results)
    if not results:
        return
    top_exp = quiz.explain_match(results[0]["career_id"])
    strengths = list(dict.fromkeys(top_exp.get("matched_interests", []) + top_exp.get("matched_traits", [])))
    weaknesses = list(top_exp.get("skills_missing", []))
    skills = list(top_exp.get("skills_have", []))
    if quiz.free_text_skills:
        skills.extend([s.strip() for s in quiz.free_text_skills.split() if len(s.strip()) > 2])
    payload = {
        "results": [
            {k: r[k] for k in ("career_id", "name", "field", "match_percentage") if k in r}
            for r in results
        ],
        "answers": dict(quiz.answers),
        "strengths": strengths,
        "weaknesses": weaknesses,
        "skills": list(dict.fromkeys(skills)),
    }
    store.set_assessment(payload)
    manager.memory.quiz_answers.update(quiz.answers)
    manager.memory.add_skills(top_exp.get("skills_have", []))
    manager.memory.add_interests(strengths)
    manager.memory.update_context(
        career_id=results[0]["career_id"],
        field=results[0]["field"],
        intent="career_quiz",
    )


def start_new_chat(target_page: str = "chat") -> None:
    """Start a fresh chat thread while preserving previously saved chats on disk."""
    store: UserStore = st.session_state["store"]
    st.session_state["manager"] = new_manager(store)
    st.session_state["messages"] = [{"role": "assistant", "content": WELCOME_MESSAGE, "meta": None}]
    st.session_state["chat_id"] = store.new_chat_id()
    st.session_state["ended"] = False
    st.session_state["page"] = target_page


def clear_current_chat() -> None:
    """Reset the active chat messages and short-term memory in place."""
    store: UserStore = st.session_state["store"]
    st.session_state["manager"] = new_manager(store)
    st.session_state["messages"] = [{"role": "assistant", "content": WELCOME_MESSAGE, "meta": None}]
    st.session_state["ended"] = False


def init_state() -> None:
    if "store" not in st.session_state:
        st.session_state["store"] = UserStore(
            st.session_state["auth"].user_data_path(st.session_state["user"])
        )
        st.session_state["mic_n"] = 0
        st.session_state["audio_cache"] = {}
        st.session_state["selected_roadmap_career"] = None
        start_new_chat(target_page="dashboard")


def load_chat(chat_id: str) -> None:
    """Open a saved chat and restore its memory so follow-ups keep working."""
    store: UserStore = st.session_state["store"]
    chat = store.get_chat(chat_id)
    if chat is None:
        return
    manager = new_manager(store)
    restore_memory(manager.memory, chat["memory"])
    st.session_state["manager"] = manager
    st.session_state["messages"] = [dict(m, meta=m.get("meta")) for m in chat["messages"]]
    st.session_state["chat_id"] = chat_id
    st.session_state["ended"] = False
    st.session_state["page"] = "chat"


def persist() -> None:
    """Save the active chat, explored career, and user profile to disk."""
    store: UserStore = st.session_state["store"]
    manager: ConversationManager = st.session_state["manager"]
    store.save_chat(
        st.session_state["chat_id"],
        st.session_state["messages"],
        snapshot_memory(manager.memory),
    )
    store.add_explored(manager.memory.last_career_id)
    store.update_profile(manager.memory.user_skills, manager.memory.user_interests)


def stop_modes(manager: ConversationManager) -> None:
    """Exit quiz/interview modes cleanly before handling unrelated actions."""
    manager.quiz.active = False
    manager.interview.active = False


def smart_mode_ready() -> bool:
    """True when Smart mode is enabled in Settings and a Gemini key is available."""
    store: UserStore = st.session_state["store"]
    return bool(store.get_setting("smart_mode")) and get_api_key(store.get_setting("llm_api_key"), store.get_setting("llm_provider")) is not None


def smart_reply(text: str, manager: ConversationManager) -> tuple[str | None, str | None]:
    """Retrieve matching career facts + assessment context and ask the configured LLM to reply."""
    store: UserStore = st.session_state["store"]
    key = get_api_key(store.get_setting("llm_api_key"), store.get_setting("llm_provider"))
    if key is None:
        return None, "No API key configured for the selected AI provider."
    timestamps = st.session_state.get("llm_timestamps", [])
    allowed, updated_ts, rate_err = check_rate_limit(timestamps)
    st.session_state["llm_timestamps"] = updated_ts
    if not allowed:
        return None, rate_err

    provider, configured_model = get_llm_config(
        store.get_setting("llm_provider"),
        store.get_setting("llm_model"),
    )
    if configured_model == "auto":
        if "llm_model" not in st.session_state:
            st.session_state["llm_model"] = pick_model(key)
        chosen_model = st.session_state["llm_model"]
    else:
        chosen_model = configured_model

    history = [(m["role"], m["content"]) for m in st.session_state["messages"][1:-1]]
    context = build_context(
        text,
        manager.memory,
        assessment=store.get_assessment(),
        history=history,
    )
    return ask_llm(text, history, context, key, chosen_model, provider=provider)


def handle_text(text: str, via_voice: bool = False) -> None:
    """Validate input, run ConversationManager + optional Generative AI, and store messages."""
    clean_text, validation_err = validate_user_input(text)
    if validation_err or clean_text is None:
        st.session_state["input_error"] = validation_err
        return

    manager: ConversationManager = st.session_state["manager"]
    store: UserStore = st.session_state["store"]
    messages = st.session_state["messages"]
    messages.append({"role": "user", "content": ("🎤 " + clean_text) if via_voice else clean_text, "meta": None})
    was_mode = manager.quiz.active or manager.interview.active

    typing_slot = st.empty()
    typing_slot.markdown(typing_indicator_html(), unsafe_allow_html=True)
    result = manager.respond(clean_text)
    reply = result["reply"]
    meta = {
        "intent": result["intent"],
        "confidence": result["confidence"],
        "explanation": result.get("explanation"),
        "chart": None,
        "source": None,
        "note": None,
        "prompt": clean_text,
    }
    skip_smart = MODE_INTENTS | {"goodbye", "greeting", "thanks"}
    if smart_mode_ready() and not was_mode and not result["should_exit"] and result["intent"] not in skip_smart:
        with st.spinner("Generating personalized counseling response..."):
            answer, problem = smart_reply(clean_text, manager)
        if answer:
            reply, meta["source"] = answer, "llm"
            manager.memory.replace_last_assistant_message(answer)
            if not manager.memory.last_career_id:
                ctx_careers = select_context_careers(clean_text, manager.memory)
                if ctx_careers:
                    manager.memory.update_context(
                        career_id=ctx_careers[0]["id"],
                        field=ctx_careers[0]["field"],
                    )
        else:
            meta["note"] = problem
    if result["intent"] == "career_quiz" and result["detected_career"]:
        ranked = manager.quiz.rank_careers()
        meta["chart"] = [(item["name"], item["match_percentage"]) for item in ranked]
        save_quiz_assessment(manager.quiz, ranked, store, manager)
    typing_slot.empty()

    messages.append({"role": "assistant", "content": reply, "meta": meta})
    if via_voice and store.get_setting("auto_speak"):
        st.session_state["autoplay_index"] = len(messages) - 1
    if result["should_exit"]:
        st.session_state["ended"] = True
    persist()


def retry_last_message() -> None:
    """Retry the latest user prompt (e.g., after a transient AI API or connection error)."""
    messages = st.session_state["messages"]
    if len(messages) < 3:
        return
    last_assistant = messages[-1]
    last_meta = last_assistant.get("meta") or {}
    prompt = last_meta.get("prompt") or messages[-2]["content"].removeprefix("🎤 ").strip()
    if not prompt:
        return
    messages.pop()  # remove previous assistant response
    messages.pop()  # remove previous user message so handle_text re-appends cleanly
    handle_text(prompt)


def handle_field(field: str) -> None:
    """Populate a field overview inside the chat and update memory."""
    manager: ConversationManager = st.session_state["manager"]
    stop_modes(manager)
    question = f"Explore {field}"
    reply = field_overview_text(field)
    manager.memory.add_message("user", question)
    manager.memory.update_context(field=field, intent="career_info", clear_career=True)
    manager.memory.add_message("assistant", reply)
    st.session_state["messages"].append({"role": "user", "content": question, "meta": None})
    st.session_state["messages"].append({"role": "assistant", "content": reply, "meta": None})
    persist()


def speak(text: str) -> bytes | None:
    """Cached text-to-speech helper."""
    key = hashlib.md5(text.encode("utf-8")).hexdigest()
    cache = st.session_state["audio_cache"]
    if key not in cache:
        cache[key] = synthesize_speech(clean_for_speech(text))
    return cache[key]


def render_audio(text: str, autoplay: bool) -> None:
    audio = speak(text)
    if audio:
        st.audio(audio, format="audio/mp3", autoplay=autoplay)
    else:
        st.warning("Voice output needs internet and the gTTS package: python -m pip install gTTS")


def render_meta(meta: dict) -> None:
    """Render confidence, 'Why this answer?' details, and quiz chart under assistant replies."""
    rows = explanation_rows(meta.get("explanation"))
    if meta.get("source") in ("gemini", "llm"):
        st.caption("Smart Mode: generated using CareerCompass knowledge base")
    if meta.get("note"):
        st.caption(f"Smart Mode unavailable ({meta['note']}) — showing standard response.")
    if meta["intent"] not in MODE_INTENTS:
        st.caption(
            f"Intent: {meta['intent'].replace('_', ' ').title()}  •  "
            f"Confidence: {confidence_label(meta['confidence'])}"
        )
    if rows:
        with st.expander("Why this answer?"):
            st.markdown("Top signals that guided this intent prediction:")
            for name, score in rows:
                st.markdown(f"- **{name}** (weight `{score:.2f}`)")
    if meta.get("chart"):
        import pandas as pd

        names = [name for name, _ in meta["chart"]]
        values = [value for _, value in meta["chart"]]
        st.markdown("**Top Career Matches (Cosine Similarity %)**")
        st.bar_chart(pd.DataFrame({"Match %": values}, index=names))


def open_career_in_chat(career_name: str) -> None:
    """Switch to AI Career Assistant and ask about the chosen career."""
    clean_name = career_name.split("(")[0].strip()
    st.session_state["pending"] = f"Tell me about {clean_name}"
    st.session_state["page"] = "chat"


def open_career_roadmap(career_id: str) -> None:
    """Open the dedicated Career Roadmap page pre-selected on ``career_id``."""
    st.session_state["selected_roadmap_career"] = career_id
    st.session_state["page"] = "roadmap"


# ------------------------------------------------------------------------ login
def render_login() -> None:
    """Clean lavender SaaS login / sign up / guest screen."""
    auth: AuthStore = st.session_state["auth"]
    st.markdown(theme_css("light"), unsafe_allow_html=True)
    _, middle, _ = st.columns([1, 1.35, 1])
    with middle:
        st.markdown(brand_html(), unsafe_allow_html=True)
        st.markdown(
            hero_html(
                "Welcome to CareerCompass",
                "Sign in to save your career plans, roadmaps, and AI conversations.",
            ),
            unsafe_allow_html=True,
        )
        login_tab, signup_tab = st.tabs(["Log in", "Sign up"])
        with login_tab:
            username = st.text_input("Username", key="login_user", placeholder="e.g. ayesha_k")
            password = st.text_input("Password", type="password", key="login_password")
            if st.button("Log in", key="btn_login", type="primary", use_container_width=True):
                if auth.verify(username, password):
                    st.session_state["user"] = normalize_username(username)
                    st.rerun()
                else:
                    st.error("Wrong username or password.")
        with signup_tab:
            new_user = st.text_input("Choose a username", key="signup_user", placeholder="3-20 characters")
            new_password = st.text_input("Choose a password (6+ characters)", type="password", key="signup_password")
            confirm = st.text_input("Repeat the password", type="password", key="signup_confirm")
            if st.button("Create account", key="btn_signup", type="primary", use_container_width=True):
                if new_password != confirm:
                    st.error("The two passwords do not match.")
                else:
                    created, message = auth.register(new_user, new_password)
                    if created:
                        st.session_state["user"] = normalize_username(new_user)
                        st.rerun()
                    else:
                        st.error(message)
        st.markdown("---")
        if st.button("Continue as guest", key="btn_guest", use_container_width=True):
            st.session_state["user"] = GUEST_NAME
            st.rerun()
        st.caption("Guest conversations and roadmaps are saved locally in a shared guest profile.")


if "auth" not in st.session_state:
    st.session_state["auth"] = AuthStore()
if "user" not in st.session_state:
    render_login()
    st.stop()

# ----------------------------------------------------------------------- start up
init_state()
store: UserStore = st.session_state["store"]
manager: ConversationManager = st.session_state["manager"]
theme = store.get_setting("theme")
st.markdown(theme_css(theme), unsafe_allow_html=True)

# ------------------------------------------------------------------------ sidebar
clicked: str | None = None
voice_text: str | None = None
with st.sidebar:
    st.markdown(brand_html(), unsafe_allow_html=True)
    user_label = "Guest" if st.session_state["user"] == GUEST_NAME else st.session_state["user"].capitalize()
    mode_badge = "Smart AI" if smart_mode_ready() else "Offline NLP"
    st.markdown(
        f'<div class="cc-user-pill"><span class="name">{html.escape(user_label)}</span>'
        f'<span class="badge">{html.escape(mode_badge)}</span></div>',
        unsafe_allow_html=True,
    )

    if st.button("＋  New Chat", key="btn_new_chat", type="primary", use_container_width=True):
        start_new_chat(target_page="chat")
        st.rerun()

    st.markdown('<div class="cc-section-label">Workspace</div>', unsafe_allow_html=True)
    with st.container(key="nav"):
        for page_key, icon, label in NAV_ITEMS:
            active = st.session_state["page"] == page_key
            if st.button(
                f"{icon}   {label}",
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if active else "secondary",
            ):
                st.session_state["page"] = page_key
                st.rerun()

    recent_chats = store.list_chats()[:3]
    if recent_chats:
        st.markdown('<div class="cc-section-label">Recent Chats</div>', unsafe_allow_html=True)
        for chat in recent_chats:
            short_title = chat["title"] if len(chat["title"]) <= 28 else chat["title"][:25] + "..."
            if st.button(short_title, key=f"side_chat_{chat['id']}", use_container_width=True):
                load_chat(chat["id"])
                st.rerun()

    with st.expander("Voice Input", expanded=False):
        if hasattr(st, "audio_input"):
            audio = st.audio_input("Speak to CareerCompass", key=f"mic_{st.session_state['mic_n']}")
            if audio is not None:
                data = audio.getvalue()
                digest = hashlib.md5(data).hexdigest()
                if digest != st.session_state.get("last_audio"):
                    st.session_state["last_audio"] = digest
                    st.session_state["mic_n"] += 1
                    language = LANGUAGES.get(store.get_setting("voice_language"), "en-US")
                    spoken, error = transcribe_audio(data, language)
                    if error:
                        st.session_state["voice_error"] = error
                    else:
                        voice_text = spoken
            if st.session_state.get("voice_error"):
                st.warning(st.session_state.pop("voice_error"))
        else:
            st.caption("Update Streamlit to use microphone input.")

    st.markdown("---")
    bottom_cols = st.columns([1.3, 1])
    if bottom_cols[0].button("Log out", key="btn_logout", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    if bottom_cols[1].button(
        "Dark" if theme == "light" else "Light",
        key="theme_toggle",
        help="Switch Light Lavender / Dark theme",
        use_container_width=True,
    ):
        store.set_setting("theme", "dark" if theme == "light" else "light")
        st.rerun()

# ------------------------------------------------------------- process new input
page = st.session_state["page"]
typed = (
    st.chat_input(
        "Ask anything about careers, salaries, roadmaps... (English or Roman Urdu)",
        disabled=st.session_state["ended"],
    )
    if page == "chat"
    else None
)
pending = st.session_state.pop("pending", None)
pending_field = st.session_state.pop("pending_field", None)
if clicked or voice_text or pending or pending_field:
    st.session_state["page"] = page = "chat"
if clicked:
    stop_modes(manager)

if pending_field and not st.session_state["ended"]:
    handle_field(pending_field)
incoming = typed or clicked or pending or voice_text
if incoming and not st.session_state["ended"]:
    handle_text(incoming, via_voice=bool(voice_text) and incoming == voice_text)
manager = st.session_state["manager"]


# ------------------------------------------------------------------------- pages
def page_dashboard() -> None:
    """Premium pastel-lavender SaaS home with orb, Ask Anything bar, quick actions & recent chats."""
    user = st.session_state["user"]
    greeting = "Good day! Welcome to CareerCompass" if user == GUEST_NAME else f"Welcome back, {user.capitalize()}"

    _, center, _ = st.columns([0.5, 4, 0.5])
    with center:
        st.markdown(dashboard_hero_html(greeting), unsafe_allow_html=True)

        # Rounded Ask Anything input bar
        with st.form(key="dash_ask_form", clear_on_submit=True):
            ask_cols = st.columns([5.2, 1.3])
            dash_query = ask_cols[0].text_input(
                "Ask Anything",
                label_visibility="collapsed",
                placeholder="Ask anything — e.g. 'Software engineer ki tankhwah kitni hai?' or 'How to become a lawyer?'",
                key="dash_ask_input",
            )
            submitted = ask_cols[1].form_submit_button("Ask AI →", type="primary", use_container_width=True)
            if submitted and dash_query.strip():
                st.session_state["pending"] = dash_query.strip()
                st.session_state["page"] = "chat"
                st.rerun()

    # Quick Action Cards
    st.markdown('<div class="cc-section-label">Quick Actions</div>', unsafe_allow_html=True)
    qa_cols = st.columns(4)
    for col, (target_page, title, subtitle, btn_label) in zip(qa_cols, QUICK_ACTIONS):
        with col:
            st.markdown(
                f'<div class="cc-stat"><div class="t">{html.escape(title)}</div>'
                f'<div class="s" style="margin-top:6px;min-height:36px;">{html.escape(subtitle)}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button(btn_label, key=f"qa_{target_page}", use_container_width=True):
                st.session_state["page"] = target_page
                st.rerun()

    # Live Progress Overview
    memory = manager.memory
    career = get_career_by_id(memory.last_career_id) if memory.last_career_id else None
    steps = len(career["roadmap_steps"]) if career else 0
    done = store.get_roadmap_done(career["id"], steps) if career else []
    quiz = store.last_quiz()

    st.markdown('<div class="cc-section-label">Your Progress Snapshot</div>', unsafe_allow_html=True)
    stat_cols = st.columns(4)
    stats = [
        ("", "Careers Explored", str(len(store.explored())), "of 40 careers across 10 fields"),
        ("", "Skills Noted", str(len(memory.user_skills)), "remembered across chats"),
        ("", "Roadmap Progress", f"{round(progress_fraction(done) * 100)}%" if career else "—",
         career["name"].split("(")[0].strip() if career else "pick a career"),
        ("", "Top Quiz Match", quiz[0]["name"].split("(")[0].strip() if quiz else "Not yet",
         f"{quiz[0]['match_percentage']}% match" if quiz else "take Career Assessment"),
    ]
    for col, (icon, title, value, sub) in zip(stat_cols, stats):
        col.markdown(stat_card_html(icon, title, value, sub), unsafe_allow_html=True)

    # Recent Conversations & Profile summary
    left_dash, right_dash = st.columns([1.6, 1])
    with left_dash:
        st.markdown('<div class="cc-section-label">Recent Conversations</div>', unsafe_allow_html=True)
        chats = store.list_chats()[:4]
        if not chats:
            st.info("No saved conversations yet. Type a question above or open AI Career Assistant.")
        else:
            for chat in chats:
                c_info, c_btn = st.columns([4.5, 1.2])
                c_info.markdown(
                    f'<div class="cc-card"><b>{html.escape(chat["title"])}</b><br>'
                    f'<small>{format_chat_time(chat["updated"])}  •  {chat["message_count"]} messages</small></div>',
                    unsafe_allow_html=True,
                )
                if c_btn.button("Resume", key=f"dash_open_{chat['id']}", use_container_width=True):
                    load_chat(chat["id"])
                    st.rerun()
    with right_dash:
        st.markdown('<div class="cc-section-label">Profile & Saved</div>', unsafe_allow_html=True)
        skills_preview = ", ".join(memory.user_skills[:5]) if memory.user_skills else "No skills recorded yet"
        fav_count = len(store.favorites())
        st.markdown(
            f'<div class="cc-panel"><h4>{html.escape(user_label)}\'s Profile</h4>'
            f'<p style="font-size:0.86rem;margin-bottom:6px;"><b>Saved career plans:</b> {fav_count}</p>'
            f'<p style="font-size:0.86rem;margin-bottom:0;"><b>Tracked skills:</b> {html.escape(skills_preview)}</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Manage Profile & Settings", key="dash_settings_btn", use_container_width=True):
            st.session_state["page"] = "settings"
            st.rerun()


def render_chat_context_panel() -> None:
    """Compact right panel inside AI Career Assistant showing active career & roadmap."""
    memory = manager.memory
    career = get_career_by_id(memory.last_career_id) if memory.last_career_id else None
    if career:
        st.markdown(
            f'<div class="cc-card"><b>{field_icon(career["field"])} {html.escape(career["name"])}</b><br>'
            f'<small>{html.escape(career["field"])}</small></div>',
            unsafe_allow_html=True,
        )
        favorite = store.is_favorite(career["id"])
        if st.button(
            "★ Saved to Career Plans" if favorite else "☆ Save Career Plan",
            key="btn_fav",
            use_container_width=True,
        ):
            store.toggle_favorite(career["id"])
            st.rerun()
        steps = career["roadmap_steps"]
        saved = store.get_roadmap_done(career["id"], len(steps))
        st.progress(progress_fraction(saved), text=f"Roadmap: {sum(saved)}/{len(steps)} steps")
        if st.button("Open Full Roadmap →", key="chat_open_roadmap", use_container_width=True):
            open_career_roadmap(career["id"])
            st.rerun()
        with st.expander("Roadmap Checklist"):
            done = [
                st.checkbox(f"Step {number}: {step[:36]}...", value=saved[number - 1], key=f"done_{career['id']}_{number}")
                for number, step in enumerate(steps, start=1)
            ]
            if done != saved:
                store.set_roadmap_done(career["id"], done)
                st.rerun()
    elif memory.last_field:
        st.markdown(
            f'<div class="cc-card"><b>{field_icon(memory.last_field)} {html.escape(memory.last_field)}</b><br>'
            '<small>Type any career from this field to view its roadmap and salary.</small></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="cc-card"><b>Active Context</b><br>'
            '<small>Ask about any career or field and its details will appear here.</small></div>',
            unsafe_allow_html=True,
        )
    if store.last_quiz():
        st.markdown(picks_html(store.last_quiz()), unsafe_allow_html=True)


def render_messages() -> None:
    autoplay_index = st.session_state.pop("autoplay_index", None)
    messages = st.session_state["messages"]
    for index, message in enumerate(messages):
        avatar = "🧭" if message["role"] == "assistant" else "🎓"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(to_markdown(message["content"]))
            if message.get("meta"):
                render_meta(message["meta"])
            if message["role"] == "assistant":
                is_latest = index == len(messages) - 1 and index > 0
                has_retry = is_latest and bool((message.get("meta") or {}).get("note") or (message.get("meta") or {}).get("source") in ("gemini", "llm"))
                if autoplay_index == index:
                    render_audio(message["content"], autoplay=True)
                elif has_retry:
                    b_listen, b_retry, _ = st.columns([1.2, 1.2, 5])
                    if b_listen.button("Listen", key=f"listen_{index}"):
                        render_audio(message["content"], autoplay=True)
                    if b_retry.button("Retry", key=f"retry_{index}"):
                        retry_last_message()
                        st.rerun()
                elif st.button("Listen", key=f"listen_{index}"):
                    render_audio(message["content"], autoplay=True)


def page_chat() -> None:
    """Dedicated AI Career Assistant chat workspace."""
    header_cols = st.columns([4.2, 1.2, 1.2, 1.3])
    if smart_mode_ready():
        _prov, _mod = get_llm_config(store.get_setting("llm_provider"), store.get_setting("llm_model"))
        ai_status = f"Generative AI active ({_prov.title()} • {_mod})"
    elif store.get_setting("smart_mode"):
        ai_status = "Offline knowledge mode — add GEMINI_API_KEY or GROQ_API_KEY in .env, secrets, or Settings for Generative AI"
    else:
        ai_status = "Offline knowledge mode — enable Smart Mode in Settings for Generative AI"
    header_cols[0].markdown(
        hero_html("AI Career Assistant", f"English or Roman Urdu  •  {ai_status}"),
        unsafe_allow_html=True,
    )
    if st.session_state.get("input_error"):
        st.warning(st.session_state.pop("input_error"))
    with header_cols[1]:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        if st.button("New Chat", key="btn_chat_new", use_container_width=True):
            start_new_chat(target_page="chat")
            st.rerun()
    with header_cols[2]:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", key="btn_clear_chat", use_container_width=True):
            clear_current_chat()
            st.rerun()
    with header_cols[3]:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        with st.popover("History", use_container_width=True):
            saved_chats = store.list_chats()[:8]
            if not saved_chats:
                st.caption("No saved conversations yet.")
            for c in saved_chats:
                if st.button(c["title"], key=f"pop_chat_{c['id']}", use_container_width=True):
                    load_chat(c["id"])
                    st.rerun()

    left, right = st.columns([2.4, 1])
    with left:
        if manager.quiz.active:
            st.progress(
                manager.quiz.index / len(manager.quiz.questions),
                text=f"Career Quiz: question {manager.quiz.index + 1} of {len(manager.quiz.questions)} (type 'stop' to exit)",
            )
        elif manager.interview.active:
            st.progress(
                manager.interview.index / len(manager.interview.questions),
                text=f"Mock Interview: question {manager.interview.index + 1} of {len(manager.interview.questions)} (type 'stop' to exit)",
            )

        render_messages()

        if st.session_state["ended"]:
            st.info("This conversation has ended. Click 'New Chat' to start a fresh session.")
        elif not manager.quiz.active and not manager.interview.active:
            followups = suggested_followups(
                manager.memory.last_career_id,
                manager.memory.last_field,
                manager.memory.last_intent,
            )
            st.markdown('<div class="cc-section-label">Suggested Follow-Ups</div>', unsafe_allow_html=True)
            f_cols = st.columns(len(followups))
            for idx, (col, prompt_text) in enumerate(zip(f_cols, followups)):
                if col.button(prompt_text, key=f"followup_{idx}", use_container_width=True):
                    st.session_state["pending"] = prompt_text
                    st.rerun()

    with right:
        render_chat_context_panel()

    st.caption(
        "Salary, scholarship, and exam information is approximate — please verify from official sources. "
        "CareerCompass (CS-280 AI Project)."
    )


def page_assessment() -> None:
    """Interactive Career Match Quiz & Mock Interview hub (reuses CareerQuiz & MockInterview)."""
    st.markdown(
        hero_html("Career Assessment", "Discover your top career matches with TF-IDF + cosine similarity or practice interviews."),
        unsafe_allow_html=True,
    )
    quiz_tab, interview_tab = st.tabs(["Career Match Quiz", "Mock Interview Practice"])

    with quiz_tab:
        if "ui_quiz" not in st.session_state:
            st.session_state["ui_quiz"] = CareerQuiz()
        ui_quiz: CareerQuiz = st.session_state["ui_quiz"]

        if not ui_quiz.active and "ui_quiz_outcome" not in st.session_state:
            st.markdown(
                '<div class="cc-panel"><h4>8-Question AI Career Match Quiz</h4>'
                "<p style='font-size:0.9rem;color:var(--muted);'>"
                "Answer 7 multiple-choice questions plus your current skills. CareerCompass uses "
                "TF-IDF vectors and cosine similarity to match you against all 40 careers.</p></div>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns([1.5, 2.5])
            if c1.button("Start Career Quiz", key="btn_start_ui_quiz", type="primary", use_container_width=True):
                ui_quiz.start()
                st.session_state.pop("ui_quiz_outcome", None)
                st.rerun()
            if c2.button("Or take Quiz inside AI Chat", key="btn_quiz", use_container_width=True):
                st.session_state["pending"] = "Start the career match quiz"
                st.session_state["page"] = "chat"
                st.rerun()

            if store.last_quiz():
                st.markdown('<div class="cc-section-label">Previous Quiz Results</div>', unsafe_allow_html=True)
                st.markdown(picks_html(store.last_quiz()), unsafe_allow_html=True)

        elif ui_quiz.active:
            q = ui_quiz.questions[ui_quiz.index]
            st.progress(
                ui_quiz.index / len(ui_quiz.questions),
                text=f"Question {ui_quiz.index + 1} of {len(ui_quiz.questions)}",
            )
            st.markdown(f"### {q['text']}")
            if q["options"]:
                for idx, (label, _kw) in enumerate(q["options"], start=1):
                    if st.button(f"{idx}. {label}", key=f"ui_q_{ui_quiz.index}_{idx}", use_container_width=True):
                        outcome = ui_quiz.answer(str(idx))
                        if outcome.get("done"):
                            st.session_state["ui_quiz_outcome"] = outcome
                            save_quiz_assessment(ui_quiz, outcome["results"], store, manager)
                        st.rerun()
            else:
                with st.form(key="ui_quiz_skills_form"):
                    skills_text = st.text_input(
                        "Your skills or tools",
                        placeholder="e.g. python, excel, public speaking, drawing (or 'none')",
                    )
                    if st.form_submit_button("Finish Quiz & View Matches", type="primary"):
                        outcome = ui_quiz.answer(skills_text or "none")
                        if outcome.get("done"):
                            st.session_state["ui_quiz_outcome"] = outcome
                            save_quiz_assessment(ui_quiz, outcome["results"], store, manager)
                        st.rerun()

            ctrl_cols = st.columns(3)
            if ctrl_cols[0].button("Skip Question", key="ui_quiz_skip", use_container_width=True):
                outcome = ui_quiz.answer("skip")
                if outcome.get("done"):
                    st.session_state["ui_quiz_outcome"] = outcome
                    save_quiz_assessment(ui_quiz, outcome["results"], store, manager)
                st.rerun()
            if ctrl_cols[1].button("Restart Quiz", key="ui_quiz_restart", use_container_width=True):
                ui_quiz.start()
                st.session_state.pop("ui_quiz_outcome", None)
                st.rerun()
            if ctrl_cols[2].button("Stop Quiz", key="ui_quiz_stop", use_container_width=True):
                ui_quiz.answer("stop")
                st.rerun()

        else:
            outcome = st.session_state["ui_quiz_outcome"]
            st.success("Assessment Complete — Here are your top 3 career matches!")
            results = outcome["results"]
            st.markdown(picks_html(results), unsafe_allow_html=True)

            import pandas as pd
            st.bar_chart(pd.DataFrame({"Match %": [r["match_percentage"] for r in results]}, index=[r["name"] for r in results]))

            for rank, item in enumerate(results, start=1):
                exp = ui_quiz.explain_match(item["career_id"])
                matched_reasons = ", ".join(exp["matched_interests"][:5]) or "overall profile alignment"
                missing_str = ", ".join(exp.get("missing_skills", [])[:4]) or "None"
                st.markdown(
                    f'<div class="cc-career-card"><h4>#{rank} {html.escape(item["name"])} — {item["match_percentage"]}%</h4>'
                    f'<div class="meta">{html.escape(item["field"])}</div>'
                    f'<p style="font-size:0.88rem;margin-bottom:4px;"><b>Why this career:</b> Matches your interest in {html.escape(matched_reasons)}.</p>'
                    f'<p style="font-size:0.86rem;margin-bottom:0;"><b>Key skills to build:</b> {html.escape(missing_str)}</p></div>',
                    unsafe_allow_html=True,
                )
                b1, b2 = st.columns(2)
                if b1.button(f"Open Roadmap", key=f"qres_road_{item['career_id']}", use_container_width=True):
                    open_career_roadmap(item["career_id"])
                    st.rerun()
                if b2.button(f"Ask AI Assistant", key=f"qres_chat_{item['career_id']}", use_container_width=True):
                    open_career_in_chat(item["name"])
                    st.rerun()

            if st.button("Retake Career Quiz", key="ui_quiz_retake", type="primary"):
                st.session_state.pop("ui_quiz_outcome", None)
                ui_quiz.start()
                st.rerun()

    with interview_tab:
        if "ui_interview" not in st.session_state:
            st.session_state["ui_interview"] = MockInterview()
            st.session_state["ui_interview_log"] = []
        ui_iv: MockInterview = st.session_state["ui_interview"]

        if not ui_iv.active:
            fields_list = ["General HR"] + get_all_fields()
            chosen_field = st.selectbox("Select field for mock interview", fields_list, key="iv_field_select")
            c1, c2 = st.columns([1.5, 2.5])
            if c1.button("Start 5-Question Interview", key="btn_start_ui_iv", type="primary", use_container_width=True):
                st.session_state["ui_interview_log"] = []
                ui_iv.start(None if chosen_field == "General HR" else chosen_field)
                st.rerun()
            if c2.button("Practice via AI Chat", key="btn_interview", use_container_width=True):
                st.session_state["pending"] = (
                    "Start a mock interview" if chosen_field == "General HR"
                    else f"Start a mock interview for {chosen_field}"
                )
                st.session_state["page"] = "chat"
                st.rerun()

            if st.session_state.get("ui_interview_log"):
                st.markdown('<div class="cc-section-label">Latest Session Feedback</div>', unsafe_allow_html=True)
                for entry in st.session_state["ui_interview_log"]:
                    st.markdown(f"**Q:** {entry['question']}")
                    st.info(entry["feedback"])
        else:
            q = ui_iv.questions[ui_iv.index]
            st.progress(ui_iv.index / len(ui_iv.questions), text=f"Question {ui_iv.index + 1} of {len(ui_iv.questions)}")
            st.markdown(f"### {q['question']}")
            with st.form(key=f"iv_form_{ui_iv.index}"):
                ans = st.text_area("Your answer", height=110, placeholder="Write 2-4 clear sentences with relevant skills or examples...")
                submit_ans = st.form_submit_button("Submit Answer", type="primary")
                if submit_ans:
                    res = ui_iv.answer(ans)
                    st.session_state["ui_interview_log"].append({"question": q["question"], "feedback": res["reply"]})
                    st.rerun()
            b_skip, b_stop = st.columns(2)
            if b_skip.button("Skip Question", key="iv_skip_btn", use_container_width=True):
                res = ui_iv.answer("skip")
                st.session_state["ui_interview_log"].append({"question": q["question"], "feedback": res["reply"]})
                st.rerun()
            if b_stop.button("End Interview", key="iv_stop_btn", use_container_width=True):
                ui_iv.answer("stop")
                st.rerun()


def page_roadmap() -> None:
    """Dedicated Career Roadmap tracker reusing careers.json and UserStore progress."""
    st.markdown(
        hero_html("Career Roadmap", "Track your step-by-step progression, Pakistani exams, and higher-study options."),
        unsafe_allow_html=True,
    )
    _, careers = load_careers_bundle()
    career_options = {c["id"]: f"{c['name']} ({c['field']})" for c in careers}
    ids = list(career_options.keys())

    default_id = st.session_state.get("selected_roadmap_career") or manager.memory.last_career_id or ids[0]
    default_idx = ids.index(default_id) if default_id in ids else 0

    chosen_id = st.selectbox(
        "Select a career roadmap",
        ids,
        index=default_idx,
        format_func=lambda cid: career_options[cid],
        key="roadmap_career_select",
    )
    st.session_state["selected_roadmap_career"] = chosen_id
    career = get_career_by_id(chosen_id)
    if not career:
        return

    top_left, top_right = st.columns([3, 1.1])
    with top_left:
        st.markdown(
            f'<div class="cc-card"><b>{field_icon(career["field"])} {html.escape(career["name"])}</b> — '
            f'{html.escape(career["field"])}<br><small>{html.escape(career["description"])}</small></div>',
            unsafe_allow_html=True,
        )
    with top_right:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        fav = store.is_favorite(career["id"])
        if st.button("★ Saved Plan" if fav else "☆ Save Plan", key="road_fav_btn", use_container_width=True):
            store.toggle_favorite(career["id"])
            st.rerun()
        if st.button("Ask AI about this", key="road_ask_btn", type="primary", use_container_width=True):
            open_career_in_chat(career["name"])
            st.rerun()

    steps = career["roadmap_steps"]
    saved = store.get_roadmap_done(career["id"], len(steps))
    st.progress(progress_fraction(saved), text=f"{sum(saved)} of {len(steps)} steps completed")

    col_ladder, col_checks = st.columns([1.4, 1])
    with col_ladder:
        st.markdown('<div class="cc-section-label">Progression Ladder</div>', unsafe_allow_html=True)
        st.markdown(roadmap_ladder_html(steps, saved), unsafe_allow_html=True)
    with col_checks:
        st.markdown('<div class="cc-section-label">Mark Completed Steps</div>', unsafe_allow_html=True)
        done = [
            st.checkbox(f"Step {i}: {step}", value=saved[i - 1], key=f"road_page_{career['id']}_{i}")
            for i, step in enumerate(steps, start=1)
        ]
        if done != saved:
            store.set_roadmap_done(career["id"], done)
            st.rerun()

    c_cert, c_study = st.columns(2)
    with c_cert:
        certs = "".join(f"<li>{html.escape(x)}</li>" for x in career.get("certifications_and_exams", []))
        st.markdown(f'<div class="cc-panel"><h4>Certifications & Exams</h4><ul>{certs}</ul></div>', unsafe_allow_html=True)
    with c_study:
        studies = "".join(f"<li>{html.escape(x)}</li>" for x in career.get("higher_study_options", []))
        st.markdown(f'<div class="cc-panel"><h4>Higher Study & Scholarships</h4><ul>{studies}</ul></div>', unsafe_allow_html=True)


def page_explore() -> None:
    """Browse all 10 career fields and 40 careers with search & filters."""
    st.markdown(
        hero_html("Explore Careers", "Browse all 40 Pakistani career paths across 10 academic and industry fields."),
        unsafe_allow_html=True,
    )
    fields = ["All 10 Fields"] + get_all_fields()
    f_col, s_col = st.columns([1.4, 2])
    selected_field = f_col.selectbox("Filter by field", fields, key="explore_field_filter")
    search = s_col.text_input("Search careers or skills", placeholder="e.g. Python, AI, CA, Doctor, Civil", key="explore_search")

    _, all_careers = load_careers_bundle()
    filtered = [
        c for c in all_careers
        if (selected_field == "All 10 Fields" or c["field"] == selected_field)
        and (
            not search.strip()
            or search.lower() in c["name"].lower()
            or search.lower() in c["description"].lower()
            or any(search.lower() in sk.lower() for sk in c.get("required_skills", []))
        )
    ]
    st.caption(f"Showing {len(filtered)} career(s)")

    for i in range(0, len(filtered), 2):
        cols = st.columns(2)
        for col, career in zip(cols, filtered[i : i + 2]):
            with col:
                skills_html = "".join(
                    f'<span class="cc-pill">{html.escape(s)}</span>'
                    for s in career.get("required_skills", [])[:4]
                )
                sal = career.get("salary_range_pkr", {})
                st.markdown(
                    f'<div class="cc-career-card">'
                    f'<h4>{field_icon(career["field"])} {html.escape(career["name"])}</h4>'
                    f'<div class="meta">{html.escape(career["field"])}</div>'
                    f'<p style="font-size:0.86rem;margin-bottom:8px;">{html.escape(career["description"])}</p>'
                    f'<p style="font-size:0.8rem;color:var(--muted);margin-bottom:6px;"><b>Entry salary:</b> {html.escape(sal.get("entry", "N/A"))}</p>'
                    f'<div>{skills_html}</div></div>',
                    unsafe_allow_html=True,
                )
                b1, b2, b3 = st.columns(3)
                if b1.button("Ask AI", key=f"exp_ask_{career['id']}", use_container_width=True):
                    open_career_in_chat(career["name"])
                    st.rerun()
                if b2.button("Roadmap", key=f"exp_road_{career['id']}", use_container_width=True):
                    open_career_roadmap(career["id"])
                    st.rerun()
                fav = store.is_favorite(career["id"])
                if b3.button("★ Saved" if fav else "☆ Save", key=f"exp_fav_{career['id']}", use_container_width=True):
                    store.toggle_favorite(career["id"])
                    st.rerun()


def render_field_guide(gid: str) -> None:
    """Show one field guide: degrees, scope, industry demand, roadmap and universities with fee BANDS."""
    g = FIELD_GUIDES[gid]
    esc = html.escape
    st.markdown(
        f'<div class="cc-panel"><h4>{esc(FIELD_NAMES[gid])}</h4>'
        f'<p>{esc(g["overview"])}</p>'
        f'<p><b>Degrees:</b> {esc(", ".join(g["degrees"]))} ({esc(g["duration"])})<br>'
        f'<b>Entry:</b> {esc(g["entry"])}<br><b>Tests:</b> {esc(g["tests"])}</p>'
        f'<p><b>Scope in Pakistan / industry demand:</b> {esc(g["scope_pk"])}<br>'
        f'<b>Scope abroad:</b> {esc(g["scope_abroad"])}<br>'
        f'<b>Industries:</b> {esc(", ".join(g["industries"]))}</p></div>',
        unsafe_allow_html=True,
    )
    steps = "".join(
        f"<li><b>{esc(t)}</b> ({esc(d)}): {esc(x)}</li>" for t, x, d in g["roadmap"]
    )
    st.markdown(f'<div class="cc-panel"><h4>Roadmap</h4><ol>{steps}</ol></div>', unsafe_allow_html=True)
    rows = "".join(
        f"<tr><td>{esc(u['name'])}</td><td>{esc(u['city'])}</td><td>{esc(u['sector'])}</td>"
        f"<td>{esc(FEE_BANDS[u['tier']]['label'])}</td><td>{esc(u['programs'])}</td></tr>"
        for u in g["universities"]
    )
    st.markdown(
        '<div class="cc-panel"><h4>Universities (approximate fee level)</h4>'
        '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse">'
        "<tr><th align=left>University</th><th align=left>City</th><th align=left>Sector</th>"
        f"<th align=left>Fee level</th><th align=left>Programmes</th></tr>{rows}</table></div></div>",
        unsafe_allow_html=True,
    )
    used = sorted({u["tier"] for u in g["universities"]})
    with st.expander("What do the fee levels mean?"):
        for tier in used:
            st.write(f"**{FEE_BANDS[tier]['label']}:** {FEE_BANDS[tier]['range']}")
        st.caption(FEE_DISCLAIMER)
        st.caption(SCHOLARSHIP_NOTE)


def page_universities() -> None:
    """Pakistan-specific entry tests, regulatory bodies, degrees, and scholarship guide from careers.json."""
    st.markdown(
        hero_html(
            "Pakistan Universities & Entry Tests",
            "Entry tests (ECAT, NET, MDCAT, LAT, GAT), regulatory councils, and scholarship options per field.",
        ),
        unsafe_allow_html=True,
    )
    uni_data = extract_pakistan_university_info()
    fields = get_all_fields()
    chosen_field = st.selectbox("Select field", fields, key="uni_field_select")
    info = uni_data.get(chosen_field, {})

    c1, c2 = st.columns(2)
    with c1:
        items = "".join(f"<li>{html.escape(x)}</li>" for x in info.get("exams_and_bodies", []))
        st.markdown(
            f'<div class="cc-panel"><h4>{field_icon(chosen_field)} Entry Tests, Licenses & Certifications</h4>'
            f'<ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )
    with c2:
        items = "".join(f"<li>{html.escape(x)}</li>" for x in info.get("degrees_and_scholarships", []))
        st.markdown(
            '<div class="cc-panel"><h4>Pakistani Degrees & Higher-Study Scholarships</h4>'
            f'<ul>{items}</ul></div>',
            unsafe_allow_html=True,
        )

    guide_ids = CAREER_FIELD_TO_GUIDES.get(chosen_field, [])
    if guide_ids:
        st.markdown('<div class="cc-section-label">Field Guide: Roadmap, Universities & Fee Levels</div>', unsafe_allow_html=True)
        if len(guide_ids) == 1:
            render_field_guide(guide_ids[0])
        else:
            for tab, gid in zip(st.tabs([FIELD_NAMES[g] for g in guide_ids]), guide_ids):
                with tab:
                    render_field_guide(gid)

    st.markdown('<div class="cc-section-label">Careers in This Field</div>', unsafe_allow_html=True)
    field_careers = get_careers_by_field(chosen_field)
    cols = st.columns(len(field_careers))
    for col, career in zip(cols, field_careers):
        if col.button(career["name"].split("(")[0].strip(), key=f"uni_c_{career['id']}", use_container_width=True):
            open_career_roadmap(career["id"])
            st.rerun()

    disclaimer, _ = load_careers_bundle()
    st.caption(f"Note: {disclaimer}")


def page_compare() -> None:
    """Interactive side-by-side career comparison powered by matcher.compare_careers()."""
    st.markdown(
        hero_html("Career Comparison", "Compare any two careers side by side across scope, PKR salary, skills, and exams."),
        unsafe_allow_html=True,
    )
    _, careers = load_careers_bundle()
    labels = {c["id"]: f"{c['name']} ({c['field']})" for c in careers}
    ids = list(labels.keys())

    col_a, col_b = st.columns(2)
    id_a = col_a.selectbox("Career A", ids, index=0, format_func=lambda x: labels[x], key="cmp_a")
    id_b = col_b.selectbox("Career B", ids, index=min(2, len(ids) - 1), format_func=lambda x: labels[x], key="cmp_b")

    if id_a == id_b:
        st.info("Select two different careers to view a side-by-side comparison.")
        return

    comp = compare_careers(id_a, id_b)
    ca, cb = comp["career_a"], comp["career_b"]

    c1, c2 = st.columns(2)
    for col, side, info in ((c1, "a", ca), (c2, "b", cb)):
        sal = comp["salary_range_pkr"][side]
        skills = "".join(f'<span class="cc-pill">{html.escape(s)}</span>' for s in comp["required_skills"][side])
        certs = "".join(f"<li>{html.escape(x)}</li>" for x in comp["certifications_and_exams"][side])
        col.markdown(
            f'<div class="cc-career-card">'
            f'<h4>{field_icon(info["field"])} {html.escape(info["name"])}</h4>'
            f'<div class="meta">{html.escape(info["field"])}</div>'
            f'<p style="font-size:0.86rem;"><b>Pakistan Scope:</b> {html.escape(comp["pakistan_scope"][side])}</p>'
            f'<p style="font-size:0.86rem;"><b>Abroad Scope:</b> {html.escape(comp["abroad_scope"][side])}</p>'
            f'<p style="font-size:0.86rem;"><b>PKR Salary:</b><br>'
            f'• Entry: {html.escape(sal.get("entry", "N/A"))}<br>'
            f'• Mid: {html.escape(sal.get("mid", "N/A"))}<br>'
            f'• Senior: {html.escape(sal.get("senior", "N/A"))}</p>'
            f'<p style="font-size:0.86rem;"><b>Freelancing:</b> {html.escape(comp["freelancing_options"][side])}</p>'
            f'<p style="font-size:0.86rem;margin-bottom:4px;"><b>Key Skills:</b></p><div>{skills}</div>'
            f'<p style="font-size:0.86rem;margin-top:8px;margin-bottom:4px;"><b>Certifications & Exams:</b></p>'
            f'<ul style="font-size:0.84rem;margin-bottom:0;">{certs}</ul>'
            "</div>",
            unsafe_allow_html=True,
        )

    shared = comp["required_skills"].get("shared_skills", [])
    if shared:
        st.info("Overlapping skills: " + ", ".join(shared))
    st.caption(f"Note: {comp['disclaimer']}")


def page_saved() -> None:
    """Unified Saved Career Plans (starred careers) and Saved Conversation History."""
    st.markdown(
        hero_html("Saved Career Plans", "Revisit your starred careers, roadmap progress, and past AI conversations."),
        unsafe_allow_html=True,
    )
    tab_plans, tab_chats = st.tabs(["Saved Careers", "Conversation History"])

    with tab_plans:
        favorites = store.favorites()
        if not favorites:
            st.info("No saved career plans yet. Save any career from Explore Careers, Career Roadmap, or AI Assistant.")
        for career_id in favorites:
            career = get_career_by_id(career_id)
            if career is None:
                continue
            steps = len(career["roadmap_steps"])
            done = store.get_roadmap_done(career_id, steps)
            pct = round(progress_fraction(done) * 100)
            info, btn_road, btn_ask, btn_rm = st.columns([4.5, 1.3, 1.3, 1])
            info.markdown(
                f'<div class="cc-card"><b>{field_icon(career["field"])} {html.escape(career["name"])}</b><br>'
                f'<small>{html.escape(career["field"])}  •  Roadmap {pct}% complete</small></div>',
                unsafe_allow_html=True,
            )
            if btn_road.button("Roadmap", key=f"fav_road_{career_id}", use_container_width=True):
                open_career_roadmap(career_id)
                st.rerun()
            if btn_ask.button("Ask AI", key=f"fav_open_{career_id}", use_container_width=True):
                open_career_in_chat(career["name"])
                st.rerun()
            if btn_rm.button("Remove", key=f"fav_remove_{career_id}", use_container_width=True):
                store.toggle_favorite(career_id)
                st.rerun()

    with tab_chats:
        chats = store.list_chats()
        if not chats:
            st.info("No saved conversations yet. Start chatting in AI Career Assistant and your chats are saved here.")
        for chat in chats:
            info, open_col, delete_col = st.columns([5.8, 1.3, 0.9])
            info.markdown(
                f'<div class="cc-card"><b>{html.escape(chat["title"])}</b><br>'
                f'<small>{format_chat_time(chat["updated"])}  •  {chat["message_count"]} messages</small></div>',
                unsafe_allow_html=True,
            )
            if open_col.button("Open", key=f"open_{chat['id']}", use_container_width=True):
                load_chat(chat["id"])
                st.rerun()
            if delete_col.button("Delete", key=f"del_{chat['id']}", use_container_width=True):
                store.delete_chat(chat["id"])
                st.rerun()


def page_settings() -> None:
    """User profile, appearance, voice, optional Smart Mode, data controls, and project info."""
    st.markdown(
        hero_html("Settings & Profile", "Customize theme, voice options, Smart Mode, and your saved profile."),
        unsafe_allow_html=True,
    )

    profile = store.profile()
    st.markdown(
        f'<div class="cc-panel"><h4>Student Profile ({html.escape(st.session_state["user"])})</h4>'
        f'<p style="font-size:0.88rem;margin-bottom:4px;"><b>Remembered skills:</b> '
        f'{html.escape(", ".join(profile["skills"]) or "None yet")}</p>'
        f'<p style="font-size:0.88rem;margin-bottom:0;"><b>Remembered interests:</b> '
        f'{html.escape(", ".join(profile["interests"]) or "None yet")}</p></div>',
        unsafe_allow_html=True,
    )

    col_app, col_voice = st.columns(2)
    with col_app:
        st.markdown("**Appearance**")
        choice = st.radio(
            "Theme",
            ["Light", "Dark"],
            index=0 if theme == "light" else 1,
            horizontal=True,
            key="theme_choice",
        )
        if choice.lower() != theme:
            store.set_setting("theme", choice.lower())
            st.rerun()
    with col_voice:
        st.markdown("**Voice**")
        auto_speak = st.toggle(
            "Read replies aloud after voice input",
            value=bool(store.get_setting("auto_speak")),
            key="auto_speak_toggle",
        )
        if auto_speak != bool(store.get_setting("auto_speak")):
            store.set_setting("auto_speak", auto_speak)
        languages = list(LANGUAGES)
        current = store.get_setting("voice_language")
        language = st.radio(
            "Microphone language",
            languages,
            index=languages.index(current) if current in languages else 0,
            horizontal=True,
            key="voice_language_choice",
        )
        if language != current:
            store.set_setting("voice_language", language)

    st.markdown("---")
    st.markdown("**Generative AI Counseling (Configurable LLM + RAG)**")
    st.caption(
        "CareerCompass retrieves relevant careers, universities, salaries, and your submitted Career Assessment "
        "before calling the configured generative model. If no API key is set, it runs honestly in offline knowledge mode."
    )
    smart = st.toggle("Enable Generative AI (Smart Mode)", value=bool(store.get_setting("smart_mode")), key="smart_mode_toggle")
    if smart != bool(store.get_setting("smart_mode")):
        store.set_setting("smart_mode", smart)
        st.rerun()

    cfg_cols = st.columns(2)
    cur_provider = store.get_setting("llm_provider") or "gemini"
    chosen_provider = cfg_cols[0].selectbox(
        "AI Provider",
        list(SUPPORTED_PROVIDERS),
        index=list(SUPPORTED_PROVIDERS).index(cur_provider) if cur_provider in SUPPORTED_PROVIDERS else 0,
        key="llm_provider_select",
    )
    if chosen_provider != cur_provider:
        store.set_setting("llm_provider", chosen_provider)

    cur_model = store.get_setting("llm_model") or "auto"
    chosen_model = cfg_cols[1].selectbox(
        "Model",
        list(SUPPORTED_MODELS),
        index=list(SUPPORTED_MODELS).index(cur_model) if cur_model in SUPPORTED_MODELS else 0,
        key="llm_model_select",
    )
    if chosen_model != cur_model:
        store.set_setting("llm_model", chosen_model)
        st.session_state.pop("llm_model", None)

    if get_api_key(None, store.get_setting("llm_provider")):
        st.caption("API key detected from environment / .env / Streamlit secrets.")
    key_text = st.text_input(
        "API key (for the selected provider)",
        value=store.get_setting("llm_api_key") or "",
        type="password",
        key="llm_key_input",
        help="Optional local override saved in data/users/ (ignored by Git). Recommended: set GEMINI_API_KEY in .env or Streamlit secrets.",
    )
    if st.button("Save key", key="btn_save_key"):
        store.set_setting("llm_api_key", key_text.strip())
        st.session_state.pop("llm_model", None)
        st.rerun()
    if smart_mode_ready():
        st.success("Generative AI is configured and active.")
    elif smart:
        st.info(
            "No API key configured yet — currently using offline knowledge mode. "
            "Set `GEMINI_API_KEY` in `.env` (see `.env.example`), Streamlit Secrets, or above to enable genuine AI responses."
        )

    st.markdown("---")
    st.markdown("**Your Saved Data & Session Memory**")
    st.caption(
        f"Conversation memory is session-based; saved chats ({len(store.list_chats())}) are stored locally in `{store.path}` (not a cloud database)."
    )
    confirm = st.checkbox("I want to delete all saved chats", key="confirm_clear")
    if st.button("Delete all chats", key="btn_clear", disabled=not confirm):
        store.clear_chats()
        st.rerun()

    with st.expander("About CareerCompass (CS-280 AI Project)"):
        _, careers = load_careers_bundle()
        st.markdown(
            f"**CareerCompass** covers **{len(careers)} careers** across **10 fields** in **English and Roman Urdu**.\n\n"
            "- **NLP & Intent Classifier:** Regex cleaning, Roman Urdu normalization, `rapidfuzz` typo correction, "
            "word + char n-gram TF-IDF with Logistic Regression.\n"
            "- **Career Match Quiz:** TF-IDF vectors + cosine similarity.\n"
            "- **Mock Interview:** Deterministic fuzzy keyword coverage + length/clarity scoring.\n"
            "- **Note:** Salary, scholarship, and exam information is approximate—always verify from official sources."
        )


def page_training() -> None:
    st.title("NLP & Model Training")

    st.subheader("1. NLP pipeline (live demo)")
    text = st.text_input("Type a sentence", "mujhe softwre enginer ki salary batao")
    if text.strip():
        tokens = preprocess(text)
        urdu = normalize_roman_urdu(tokens)
        fixed = correct_typos(urdu, build_vocabulary())
        st.write("**Tokens (stopwords removed):**", " | ".join(tokens))
        st.write("**Roman Urdu mapped to English:**", " | ".join(urdu))
        st.write("**Typos corrected:**", " | ".join(fixed))
        result = get_classifier().predict(text)
        st.success(f"Intent: {result['intent']}  (confidence {result['confidence']:.0%})")

    st.subheader("2. Train and evaluate the model")
    if st.button("Train model", type="primary"):
        with st.spinner("Training..."):
            st.session_state["report"] = run_training()
    report = st.session_state.get("report")
    if not report:
        return
    cols = st.columns(4)
    cols[0].metric("Training sentences", report["train_samples"])
    cols[1].metric("Test sentences", report["test_samples"])
    cols[2].metric("Test accuracy", f"{report['test_accuracy']:.1%}")
    cols[3].metric("Macro F1", f"{report['test_f1']:.1%}")
    st.write("**Model comparison (5-fold cross-validation)**")
    st.table({"Model": list(report["comparison"]),
              "Accuracy": [f"{v:.1%}" for v in report["comparison"].values()]})
    st.write(f"**Without NLP preprocessing:** {report['cv_without_nlp']:.1%}  |  "
             f"**With NLP:** {report['cv_with_nlp']:.1%}  |  **Best C:** {report['best_C']}")
    st.write("**Confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(report["confusion_matrix"],
                              index=report["labels"], columns=report["labels"]))


PAGES = {
    "training": page_training,
    "dashboard": page_dashboard,
    "assessment": page_assessment,
    "chat": page_chat,
    "roadmap": page_roadmap,
    "explore": page_explore,
    "universities": page_universities,
    "compare": page_compare,
    "saved": page_saved,
    "settings": page_settings,
}
PAGES.get(st.session_state["page"], page_dashboard)()
