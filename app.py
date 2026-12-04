"""
app.py
------
CareerCompass web interface (Streamlit): royal blue + beige theme, chat layout,
quick-action buttons, a roadmap ladder with progress tracking and a
"Why this answer?" panel that explains the intent prediction.

Run from the project folder with:
    streamlit run app.py

The page only SHOWS things. All the thinking happens in the chatbot package:
    chatbot/conversation.py  -> ConversationManager (NLP, intent, memory, quiz, interview)
    chatbot/ui_helpers.py    -> colours, logo, ladder HTML and other small helpers
"""

from __future__ import annotations

import streamlit as st

from chatbot.conversation import ConversationManager
from chatbot.intents import IntentClassifier
from chatbot.matcher import get_all_fields, get_career_by_id
from chatbot.memory import ConversationMemory
from chatbot.ui_helpers import (
    CSS,
    SUGGESTIONS,
    WELCOME_MESSAGE,
    compass_svg,
    confidence_label,
    explanation_rows,
    field_icon,
    field_overview_text,
    header_html,
    progress_fraction,
    roadmap_ladder_html,
    to_markdown,
)

MODE_INTENTS = {"career_quiz", "mock_interview"}

st.set_page_config(page_title="CareerCompass", page_icon="🧭", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training the intent model...")
def get_classifier() -> IntentClassifier:
    """Train the intent classifier once and share it between all chats."""
    return IntentClassifier()


def new_manager() -> ConversationManager:
    """A fresh conversation with its own memory."""
    return ConversationManager(classifier=get_classifier(), memory=ConversationMemory())


def init_state() -> None:
    if "manager" not in st.session_state:
        st.session_state["manager"] = new_manager()
        st.session_state["messages"] = [{"role": "assistant", "content": WELCOME_MESSAGE, "meta": None}]
        st.session_state["ended"] = False


def stop_modes(manager: ConversationManager) -> None:
    """Leave the quiz/interview so a button click is not read as an answer."""
    manager.quiz.active = False
    manager.interview.active = False


def handle_text(text: str) -> None:
    """Send one user message through the ConversationManager and store both messages."""
    manager: ConversationManager = st.session_state["manager"]
    messages = st.session_state["messages"]
    messages.append({"role": "user", "content": text, "meta": None})
    result = manager.respond(text)
    meta = {
        "intent": result["intent"],
        "confidence": result["confidence"],
        "explanation": result.get("explanation"),
        "chart": None,
    }
    if result["intent"] == "career_quiz" and result["detected_career"]:
        # The quiz just finished: keep the top-3 match percentages for a small bar chart
        meta["chart"] = [(item["name"], item["match_percentage"]) for item in manager.quiz.rank_careers()]
    messages.append({"role": "assistant", "content": result["reply"], "meta": meta})
    if result["should_exit"]:
        st.session_state["ended"] = True


def handle_field(field: str) -> None:
    """Sidebar field button: list the careers of that field and remember the field."""
    manager: ConversationManager = st.session_state["manager"]
    stop_modes(manager)
    question = f"Explore {field}"
    reply = field_overview_text(field)
    manager.memory.add_message("user", question)
    manager.memory.update_context(field=field, intent="career_info", clear_career=True)
    manager.memory.add_message("assistant", reply)
    st.session_state["messages"].append({"role": "user", "content": question, "meta": None})
    st.session_state["messages"].append({"role": "assistant", "content": reply, "meta": None})


def render_meta(meta: dict) -> None:
    """Intent, confidence, 'Why this answer?' and the quiz chart under an assistant message."""
    rows = explanation_rows(meta.get("explanation"))
    if meta["intent"] not in MODE_INTENTS:
        st.caption(f"Intent: {meta['intent'].replace('_', ' ')}  |  Confidence: {confidence_label(meta['confidence'])}")
    if rows:
        with st.expander("Why this answer?"):
            st.markdown("The model picked this intent mainly because of these words and letter patterns:")
            for name, score in rows:
                st.markdown(f"- **{name}** (weight {score:.2f})")
    if meta.get("chart"):
        import pandas as pd  # imported here so the page starts faster

        names = [name for name, _ in meta["chart"]]
        values = [value for _, value in meta["chart"]]
        st.markdown("**Your top matches (cosine similarity %)**")
        st.bar_chart(pd.DataFrame({"Match %": values}, index=names))


init_state()
manager: ConversationManager = st.session_state["manager"]

# ----------------------------------------------------------------- sidebar, part 1
clicked: str | None = None
with st.sidebar:
    st.markdown(f'<div style="text-align:center">{compass_svg(72)}</div>', unsafe_allow_html=True)
    st.markdown("### Quick actions")
    if st.button("🧭 Take the career quiz", key="btn_quiz", use_container_width=True):
        clicked = "Start the career match quiz"
    if st.button("🎤 Mock interview", key="btn_interview", use_container_width=True):
        clicked = "Start a mock interview"
    if st.button("📋 Show all fields", key="btn_fields", use_container_width=True):
        clicked = "Show all 10 career fields"
    if st.button("🆘 Help", key="btn_help", use_container_width=True):
        clicked = "What can you do? Help me"
    st.markdown("### Explore a field")
    for field_name in get_all_fields():
        if st.button(f"{field_icon(field_name)} {field_name}", key=f"field_{field_name}", use_container_width=True):
            handle_field(field_name)

# ------------------------------------------------------------- process new input
typed = st.chat_input(
    "Ask about careers, salaries, roadmaps... (English or Roman Urdu)",
    disabled=st.session_state["ended"],
)
if clicked:
    stop_modes(manager)
pending = st.session_state.pop("pending", None)  # a suggestion chip chosen on the previous run
incoming = typed or clicked or pending
if incoming and not st.session_state["ended"]:
    handle_text(incoming)

# --------------------------------------------------------------------- main page
st.markdown(header_html(), unsafe_allow_html=True)

if manager.quiz.active:
    st.progress(
        manager.quiz.index / len(manager.quiz.questions),
        text=f"Career quiz: question {manager.quiz.index + 1} of {len(manager.quiz.questions)} (type 'stop' to leave)",
    )
elif manager.interview.active:
    st.progress(
        manager.interview.index / len(manager.interview.questions),
        text=f"Mock interview: question {manager.interview.index + 1} of {len(manager.interview.questions)} (type 'stop' to leave)",
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"], avatar="🧭" if message["role"] == "assistant" else "🎓"):
        st.markdown(to_markdown(message["content"]))
        if message.get("meta"):
            render_meta(message["meta"])

if len(st.session_state["messages"]) == 1 and not st.session_state["ended"]:
    st.markdown("**Try one of these:**")
    columns = st.columns(2)
    for index, suggestion in enumerate(SUGGESTIONS):
        if columns[index % 2].button(suggestion, key=f"chip_{index}", use_container_width=True):
            st.session_state["pending"] = suggestion
            st.rerun()

if st.session_state["ended"]:
    st.info("This chat has ended. Click 'New chat' in the sidebar to start again.")

st.caption(
    "Salary, scholarship and exam information is approximate - please verify it from official sources. "
    "CareerCompass is a student project for CS-280 (Artificial Intelligence)."
)

# ----------------------------------------------------------------- sidebar, part 2
memory = manager.memory
career = get_career_by_id(memory.last_career_id) if memory.last_career_id else None
with st.sidebar:
    st.markdown("---")
    if career:
        st.markdown(f"### {field_icon(career['field'])} Now exploring")
        st.markdown(
            f'<div class="cc-card"><b>{career["name"]}</b><br>{career["field"]}</div>',
            unsafe_allow_html=True,
        )
        steps = career["roadmap_steps"]
        with st.expander("Track my roadmap progress"):
            done = [
                st.checkbox(f"Step {number} done", key=f"done_{career['id']}_{number}")
                for number in range(1, len(steps) + 1)
            ]
        st.progress(progress_fraction(done), text=f"{sum(done)} of {len(steps)} steps done")
        st.markdown("**Roadmap ladder**")
        st.markdown(roadmap_ladder_html(steps, done), unsafe_allow_html=True)
    elif memory.last_field:
        st.markdown(f"### {field_icon(memory.last_field)} {memory.last_field}")
        st.caption("Type the name of one of its careers to see the roadmap.")
    else:
        st.caption("Ask about a career and its roadmap ladder will appear here.")
    if st.button("🔄 New chat", key="btn_reset", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
