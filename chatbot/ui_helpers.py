"""
chatbot/ui_helpers.py
---------------------
Small, Streamlit-free helpers for the CareerCompass web interface (``app.py``).

Keeping them outside ``app.py`` makes them easy to test and easy to explain in the viva:
the page only shows things, these functions decide WHAT to show.

Colour palette (royal blue + beige):
    royal blue  #4169E1   deep blue  #1F3FAE   navy text  #14213D
    beige       #F5F0E1   sand       #E8DCC4
"""

from __future__ import annotations

import html
import re
from typing import Any

from chatbot.matcher import get_careers_by_field

ROYAL_BLUE = "#4169E1"
DEEP_BLUE = "#1F3FAE"
NAVY = "#14213D"
BEIGE = "#F5F0E1"
SAND = "#E8DCC4"

FIELD_ICONS: dict[str, str] = {
    "Computer Science/IT/AI": "💻",
    "Electrical Engineering": "⚡",
    "Mechanical Engineering": "⚙️",
    "Civil Engineering": "🏗️",
    "Business & Management": "📊",
    "Accounting & Finance": "💰",
    "Medical & Pharmacy": "🩺",
    "Media & Design": "🎨",
    "Law": "⚖️",
    "Psychology & Education": "🧠",
}

SUGGESTIONS: list[str] = [
    "Tell me about Software Engineer",
    "Doctor ki tankhwah kitni hai?",
    "Compare Software Engineer and Data Scientist",
    "Start the career match quiz",
    "Start a mock interview",
]

WELCOME_MESSAGE = (
    "Assalam-o-Alaikum! I am **CareerCompass**, your career guide for Pakistani students. "
    "Ask me in English or Roman Urdu about careers, salaries, roadmaps, certifications, "
    "scholarships and skill gaps. Not sure what to study? Say **career quiz** and I will "
    "find your best matches."
)

# CSS injected once by app.py (royal blue + beige theme)
CSS = f"""
<style>
.stApp {{ background-color: {BEIGE}; color: {NAVY}; }}
section[data-testid="stSidebar"] {{ background-color: {SAND}; }}
h1, h2, h3, h4 {{ color: {DEEP_BLUE}; }}
.cc-header {{
    display: flex; align-items: center; gap: 16px; padding: 14px 20px; margin-bottom: 8px;
    background: linear-gradient(90deg, {DEEP_BLUE}, {ROYAL_BLUE}); border-radius: 14px; color: white;
}}
.cc-header h1 {{ color: white; margin: 0; font-size: 1.9rem; }}
.cc-header p {{ margin: 0; color: {BEIGE}; font-size: 0.95rem; }}
.cc-card {{
    background: white; border: 1px solid {SAND}; border-left: 5px solid {ROYAL_BLUE};
    border-radius: 10px; padding: 10px 14px; margin: 6px 0; color: {NAVY};
}}
.cc-ladder {{ list-style: none; padding-left: 0; margin: 6px 0; }}
.cc-step {{
    position: relative; margin: 0 0 6px 14px; padding: 6px 10px 6px 18px; font-size: 0.85rem;
    background: white; border-radius: 8px; border-left: 4px solid {ROYAL_BLUE}; color: {NAVY};
}}
.cc-step.done {{ background: {ROYAL_BLUE}; color: white; border-left-color: {DEEP_BLUE}; }}
.cc-step b {{ color: {DEEP_BLUE}; }}
.cc-step.done b {{ color: {BEIGE}; }}
div[data-testid="stChatMessage"] {{
    background-color: #FFFFFF; border: 1px solid {SAND}; border-radius: 12px;
}}
.stButton > button {{
    background-color: {ROYAL_BLUE}; color: white; border: none; border-radius: 10px;
}}
.stButton > button:hover {{ background-color: {DEEP_BLUE}; color: white; }}
</style>
"""


def compass_svg(size: int = 56) -> str:
    """Inline SVG compass logo (royal blue ring, beige face, red-and-white needle)."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="50" cy="50" r="46" fill="{BEIGE}" stroke="{DEEP_BLUE}" stroke-width="6"/>'
        f'<circle cx="50" cy="50" r="38" fill="none" stroke="{ROYAL_BLUE}" stroke-width="2" stroke-dasharray="3 5"/>'
        f'<polygon points="50,14 58,50 50,46 42,50" fill="#C0392B"/>'
        f'<polygon points="50,86 42,50 50,54 58,50" fill="{DEEP_BLUE}"/>'
        f'<circle cx="50" cy="50" r="4" fill="{NAVY}"/>'
        f'<text x="50" y="12" text-anchor="middle" font-size="9" fill="{NAVY}" font-family="Arial">N</text>'
        "</svg>"
    )


def header_html() -> str:
    """Top banner with logo, name and tagline."""
    return (
        f'<div class="cc-header">{compass_svg(60)}'
        "<div><h1>CareerCompass</h1>"
        "<p>Your AI career guide for Pakistani students - English and Roman Urdu</p></div></div>"
    )


def field_icon(field: str | None) -> str:
    """Emoji icon for a career field (compass for unknown fields)."""
    return FIELD_ICONS.get(field or "", "🧭")


def to_markdown(text: str) -> str:
    """Turn single line breaks into Markdown line breaks so replies keep their layout."""
    return re.sub(r"(?<!\n)\n(?!\n)", "  \n", text or "")


def confidence_label(confidence: float) -> str:
    """Human readable confidence, e.g. 'High (82%)'."""
    pct = round(max(0.0, min(1.0, float(confidence))) * 100)
    level = "High" if pct >= 60 else "Medium" if pct >= 40 else "Low"
    return f"{level} ({pct}%)"


def explanation_rows(explanation: dict[str, Any] | None, limit: int = 6) -> list[tuple[str, float]]:
    """Top words/n-grams behind a prediction, for the 'Why this answer?' panel."""
    if not explanation:
        return []
    rows = [(str(name).strip(), float(score)) for name, score in explanation.get("top_features", [])]
    return rows[:limit]


def roadmap_ladder_html(steps: list[str], done: list[bool] | None = None) -> str:
    """Ladder-style roadmap: one box per step, finished steps are filled royal blue."""
    done = done or [False] * len(steps)
    items = []
    for number, step in enumerate(steps, start=1):
        finished = number - 1 < len(done) and done[number - 1]
        css = "cc-step done" if finished else "cc-step"
        mark = "✔ " if finished else ""
        items.append(f'<li class="{css}"><b>{mark}Step {number}</b><br>{html.escape(step)}</li>')
    return '<ul class="cc-ladder">' + "".join(items) + "</ul>"


def progress_fraction(done: list[bool]) -> float:
    """Share of finished roadmap steps between 0.0 and 1.0."""
    return (sum(1 for flag in done if flag) / len(done)) if done else 0.0


def field_overview_text(field: str) -> str:
    """Reply shown when a student clicks a field in the sidebar (lists its careers)."""
    lines = [f"Here are the careers under **{field}**:"]
    for number, career in enumerate(get_careers_by_field(field), start=1):
        lines.append(f"{number}. **{career['name']}**: {career['description'].split('.')[0]}.")
    lines.append("Which one would you like to explore? Type its name.")
    return "\n".join(lines)
