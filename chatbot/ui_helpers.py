"""
chatbot/ui_helpers.py
---------------------
Streamlit-free UI helpers, theme CSS, and HTML components for CareerCompass.

Design palette (Pastel Lavender SaaS):
    Background:       Very light lavender-white (#F7F5FC -> #FFFFFF)
    Surface / Cards:  Clean white (#FFFFFF) with subtle lavender-grey borders (#E5E1F2)
    Primary:          Pastel lavender (#DCD4FA / #EFEBFB)
    Secondary:        Soft periwinkle blue (#8FA8FF / #DCE4FF)
    Accent:           Elegant purple (#7C5CFA / #5F42E3)
    Text:             Dark charcoal (#1F2430) & muted slate (#646B7D)
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any

from chatbot.matcher import get_all_fields, get_career_by_id, get_careers_by_field, load_careers_bundle

LAVENDER = "#EFEBFB"
PASTEL_LAVENDER = "#DDD5FB"
PERIWINKLE = "#8FA8FF"
SOFT_PERIWINKLE = "#E7ECFF"
PURPLE_ACCENT = "#7C5CFA"
DEEP_PURPLE = "#5F42E3"
CHARCOAL = "#1F2430"
LIGHT_BG = "#F7F5FC"
LAVENDER_BORDER = "#E5E1F2"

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
    "What scholarships are available for MS?",
]

WELCOME_MESSAGE = (
    "Assalam-o-Alaikum! I am **CareerCompass**, your AI career guide for Pakistani students. "
    "Ask me in **English** or **Roman Urdu** about careers, PKR salaries, roadmaps, certifications, "
    "scholarships, and skill gaps."
)

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": LIGHT_BG,
        "bg_grad": "linear-gradient(165deg, #F5F2FD 0%, #FFFFFF 55%, #F4F7FF 100%)",
        "surface": "#FFFFFF",
        "surface2": LAVENDER,
        "text": CHARCOAL,
        "muted": "#646B7D",
        "accent": PURPLE_ACCENT,
        "accent2": DEEP_PURPLE,
        "periwinkle": PERIWINKLE,
        "border": LAVENDER_BORDER,
        "sidebar": "#FAF9FE",
        "soft": "#EFEBFB",
        "soft_blue": SOFT_PERIWINKLE,
        "navtext": DEEP_PURPLE,
        "shadow": "0 8px 24px rgba(105, 82, 200, 0.07)",
        "shadow_sm": "0 2px 10px rgba(105, 82, 200, 0.05)",
        "user_bubble_bg": "linear-gradient(135deg, #EFEBFB 0%, #E6ECFF 100%)",
        "user_bubble_border": "#D8D0F7",
    },
    "dark": {
        "bg": "#101223",
        "bg_grad": "linear-gradient(165deg, #101223 0%, #151830 60%, #12172D 100%)",
        "surface": "#181B31",
        "surface2": "#222645",
        "text": "#ECEEF8",
        "muted": "#9CA3BF",
        "accent": "#9E87FF",
        "accent2": "#7C5CFA",
        "periwinkle": "#7B93F5",
        "border": "#2A2F4F",
        "sidebar": "#131629",
        "soft": "#26234B",
        "soft_blue": "#1E264A",
        "navtext": "#D0C4FF",
        "shadow": "0 10px 28px rgba(0, 0, 0, 0.35)",
        "shadow_sm": "0 4px 12px rgba(0, 0, 0, 0.25)",
        "user_bubble_bg": "linear-gradient(135deg, #282452 0%, #1F2A54 100%)",
        "user_bubble_border": "#3A366E",
    },
}

_STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--text);
}
.stApp {
    background: var(--bg_grad);
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stAppDeployButton"], .stDeployButton {
    display: none !important;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1180px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebarHeader"] {
    height: 2rem;
    min-height: 0;
    padding: 0.4rem 0.9rem 0 0.9rem;
    margin-bottom: 0;
}
[data-testid="stSidebarUserContent"] {
    padding-top: 0.25rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.32rem;
}

/* Typography & general elements */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"] {
    color: var(--text);
}
.stApp [data-testid="stCaptionContainer"], .stApp small {
    color: var(--muted);
}
hr {
    border-color: var(--border) !important;
    margin: 0.75rem 0 !important;
}

/* Buttons */
.stButton > button, [data-testid="stBaseButton-secondary"] {
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    font-weight: 500;
    box-shadow: var(--shadow_sm);
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
}
.stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--accent);
    color: var(--accent2);
    background: var(--soft);
}
.stButton button p {
    color: inherit !important;
}
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, var(--accent) 0%, var(--periwinkle) 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 16px rgba(124, 92, 250, 0.22) !important;
}
[data-testid="stBaseButton-primary"]:hover {
    opacity: 0.94;
}
[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
}

/* Sidebar Navigation Pills */
.st-key-nav button {
    justify-content: flex-start !important;
    text-align: left !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    box-shadow: none !important;
    border-radius: 12px !important;
    padding: 0.48rem 0.75rem !important;
    font-size: 0.9rem !important;
    color: var(--text) !important;
}
.st-key-nav button:hover {
    background: var(--soft) !important;
    border-color: var(--border) !important;
}
.st-key-nav button > div {
    justify-content: flex-start !important;
    width: 100%;
}
.st-key-nav button p {
    text-align: left !important;
}
[data-testid="stSidebar"] .st-key-nav [data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, var(--soft) 0%, var(--soft_blue) 100%) !important;
    color: var(--navtext) !important;
    border: 1px solid var(--border) !important;
    border-left: 3.5px solid var(--accent) !important;
    font-weight: 600 !important;
    box-shadow: var(--shadow_sm) !important;
}
[data-testid="stSidebar"] .st-key-nav [data-testid="stBaseButton-primary"] p {
    color: var(--navtext) !important;
}

/* Form Inputs & Selectboxes */
.stTextInput > div > div, .stSelectbox > div > div, .stMultiSelect > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    box-shadow: var(--shadow_sm);
}
.stTextInput input {
    color: var(--text) !important;
}
.st-key-dash_ask_form {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 22px;
    padding: 0.55rem 0.65rem;
    box-shadow: var(--shadow);
}
.st-key-dash_ask_form .stTextInput > div > div {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

/* Chat Area & Bubbles */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: transparent;
}
[data-testid="stChatInput"] {
    background: var(--surface);
    border: 1.5px solid var(--border);
    border-radius: 22px;
    box-shadow: var(--shadow);
    padding: 2px 6px;
}
[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent);
}
[data-testid="stChatInput"] textarea {
    color: var(--text);
    background: transparent;
}
[data-testid="stChatMessage"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.65rem;
    box-shadow: var(--shadow_sm);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--user_bubble_bg);
    border-color: var(--user_bubble_border);
}

/* Expanders, Alerts, Tabs, Progress */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: var(--shadow_sm);
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    color: var(--text);
    font-weight: 500;
}
[data-testid="stAlert"] {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 14px;
}
[data-testid="stPopoverBody"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
}
[data-testid="stAudioInput"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    border-bottom: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    color: var(--muted);
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: var(--accent2) !important;
}

/* Brand & Header */
.cc-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 4px 4px 10px 4px;
}
.cc-brand-text h2 {
    margin: 0;
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
    color: var(--text);
}
.cc-brand-text p {
    margin: 2px 0 0 0;
    color: var(--accent);
    font-weight: 600;
    font-size: 0.72rem;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.cc-user-pill {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 8px 11px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.82rem;
    box-shadow: var(--shadow_sm);
}
.cc-user-pill .name {
    font-weight: 600;
    color: var(--text);
}
.cc-user-pill .badge {
    background: var(--soft);
    color: var(--navtext);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
}

/* Dashboard Hero & Glowing Purple AI Orb */
.cc-dash-hero {
    text-align: center;
    padding: 18px 16px 10px 16px;
}
.cc-greeting-pill {
    display: inline-block;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--navtext);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    box-shadow: var(--shadow_sm);
    margin-bottom: 16px;
}
.cc-orb-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    margin: 4px 0 18px 0;
}
.cc-orb {
    position: relative;
    border-radius: 50%;
    background:
        radial-gradient(circle at 32% 28%, rgba(255, 255, 255, 0.92) 0%, rgba(255, 255, 255, 0.15) 26%, transparent 52%),
        radial-gradient(circle at 72% 78%, rgba(143, 168, 255, 0.85) 0%, transparent 58%),
        linear-gradient(135deg, #BFAFFF 0%, #7C5CFA 52%, #8FA8FF 100%);
    box-shadow:
        0 0 0 8px rgba(124, 92, 250, 0.08),
        0 14px 36px rgba(124, 92, 250, 0.34),
        inset 0 -10px 22px rgba(72, 46, 178, 0.28);
}
.cc-orb::after {
    content: "";
    position: absolute;
    inset: -10px;
    border-radius: 50%;
    border: 1px solid rgba(124, 92, 250, 0.18);
    pointer-events: none;
}
.cc-dash-title {
    margin: 0;
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--text);
}
.cc-dash-subtitle {
    margin: 8px auto 0 auto;
    max-width: 560px;
    font-size: 0.98rem;
    line-height: 1.55;
    color: var(--muted);
}

/* Page Hero Banner */
.cc-hero {
    background: linear-gradient(125deg, var(--surface) 0%, var(--soft) 55%, var(--soft_blue) 100%);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: var(--shadow_sm);
}
.cc-hero h2 {
    margin: 0;
    color: var(--text) !important;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.cc-hero p {
    margin: 4px 0 0 0;
    color: var(--muted) !important;
    font-size: 0.92rem;
}

/* Stat & Content Cards */
.cc-stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: var(--shadow_sm);
    height: 100%;
}
.cc-stat .t {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
}
.cc-stat .v {
    color: var(--text);
    font-size: 1.3rem;
    font-weight: 700;
    margin-top: 4px;
    letter-spacing: -0.02em;
}
.cc-stat .s {
    color: var(--muted);
    font-size: 0.75rem;
    margin-top: 2px;
}
.cc-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px 16px;
    margin: 8px 0;
    box-shadow: var(--shadow_sm);
    color: var(--text);
}
.cc-panel h4 {
    margin: 0 0 8px 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text);
}
.cc-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 14px;
    padding: 12px 15px;
    margin: 6px 0;
    box-shadow: var(--shadow_sm);
    color: var(--text);
}
.cc-career-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 10px;
    box-shadow: var(--shadow_sm);
}
.cc-career-card h4 {
    margin: 0 0 4px 0;
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--text);
}
.cc-career-card .meta {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 8px;
}
.cc-pill {
    display: inline-block;
    background: var(--soft);
    color: var(--navtext);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 0.74rem;
    font-weight: 500;
    margin: 2px 4px 2px 0;
}
.cc-bar {
    background: var(--surface2);
    border-radius: 999px;
    height: 7px;
    margin: 4px 0 9px 0;
}
.cc-bar > div {
    background: linear-gradient(90deg, var(--accent) 0%, var(--periwinkle) 100%);
    height: 7px;
    border-radius: 999px;
}
.cc-pick {
    font-size: 0.85rem;
    color: var(--text);
}

/* Roadmap Ladder */
.cc-ladder {
    list-style: none;
    padding-left: 0;
    margin: 8px 0;
}
.cc-step {
    position: relative;
    margin: 0 0 8px 4px;
    padding: 9px 12px 9px 14px;
    font-size: 0.84rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    border-left: 4px solid var(--accent);
    color: var(--text);
}
.cc-step.done {
    background: linear-gradient(135deg, var(--accent) 0%, var(--periwinkle) 100%);
    color: #FFFFFF;
    border-color: transparent;
}
.cc-step b {
    color: var(--accent2);
}
.cc-step.done b {
    color: #FFFFFF;
}

/* Typing / Loading indicator */
.cc-typing {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.82rem;
    color: var(--muted);
    box-shadow: var(--shadow_sm);
}

/* Section Label */
.cc-section-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin: 14px 0 6px 0;
}

/* Responsive adjustments for mobile and smaller laptops */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    .cc-dash-title {
        font-size: 1.55rem;
    }
    .cc-orb {
        width: 68px !important;
        height: 68px !important;
    }
    .cc-hero {
        padding: 14px 16px;
    }
    .cc-stat {
        margin-bottom: 8px;
    }
}
</style>
"""


def theme_css(theme: str = "light") -> str:
    """CSS for the light (pastel lavender) or dark theme driven by CSS variables."""
    palette = THEMES.get(theme, THEMES["light"])
    variables = ":root{" + "".join(f"--{name}:{value};" for name, value in palette.items()) + "}"
    return "<style>" + variables + _STATIC_CSS


CSS = theme_css("light")

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("dashboard", "⌂", "Dashboard"),
    ("assessment", "◎", "Career Assessment"),
    ("chat", "✦", "AI Career Assistant"),
    ("roadmap", "↗", "Career Roadmap"),
    ("explore", "⊞", "Explore Careers"),
    ("universities", "🎓", "Pakistan Universities"),
    ("compare", "⇄", "Career Comparison"),
    ("saved", "★", "Saved Career Plans"),
    ("training", "◈", "NLP & Model Training"),
    ("settings", "⚙", "Settings"),
]

# Quick category chips used in Explore & Chat helpers
CATEGORY_CHIPS: list[tuple[str, str, str, str]] = [
    ("🩺", "Doctor", "career", "Tell me about Doctor"),
    ("💻", "Engineer", "career", "Tell me about Software Engineer"),
    ("📊", "Data Science", "career", "Tell me about Data Scientist"),
    ("🎨", "Design", "field", "Media & Design"),
    ("⚖️", "Law", "field", "Law"),
    ("💼", "Business", "field", "Business & Management"),
]

QUICK_ACTIONS: list[tuple[str, str, str, str]] = [
    ("assessment", "Career Assessment", "Take the AI match quiz or mock interview", "Start Assessment"),
    ("chat", "AI Career Assistant", "Chat in English or Roman Urdu", "Open Assistant"),
    ("roadmap", "Career Roadmap", "Track step-by-step goals & exams", "View Roadmaps"),
    ("compare", "Career Comparison", "Compare salaries, scope & skills", "Compare Now"),
]


def compass_svg(size: int = 44) -> str:
    """Inline SVG compass logo in the pastel lavender, periwinkle, and purple palette."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="ccGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{PURPLE_ACCENT}"/>'
        f'<stop offset="100%" stop-color="{PERIWINKLE}"/>'
        "</linearGradient></defs>"
        f'<circle cx="50" cy="50" r="45" fill="{LAVENDER}" stroke="url(#ccGrad)" stroke-width="6"/>'
        f'<circle cx="50" cy="50" r="35" fill="#FFFFFF" stroke="{PASTEL_LAVENDER}" stroke-width="2"/>'
        f'<polygon points="50,18 59,50 50,45 41,50" fill="{PURPLE_ACCENT}"/>'
        f'<polygon points="50,82 41,50 50,55 59,50" fill="{PERIWINKLE}"/>'
        f'<circle cx="50" cy="50" r="4.5" fill="{CHARCOAL}"/>'
        "</svg>"
    )


def ai_orb_html(size: int = 88) -> str:
    """Centered glowing purple-lavender AI orb for the Dashboard hero."""
    return (
        '<div class="cc-orb-wrap">'
        f'<div class="cc-orb" style="width:{size}px;height:{size}px;" aria-hidden="true"></div>'
        "</div>"
    )


def dashboard_hero_html(greeting: str) -> str:
    """Centered SaaS dashboard hero with personalized greeting, glowing orb, and intro."""
    return (
        '<div class="cc-dash-hero">'
        f'<div class="cc-greeting-pill">{html.escape(greeting)}</div>'
        f"{ai_orb_html(88)}"
        '<h1 class="cc-dash-title">AI Career Assistant</h1>'
        '<p class="cc-dash-subtitle">'
        "Your intelligent career companion for Pakistani students. Explore 40 careers across 10 fields, "
        "compare salaries and global scope, uncover skill gaps, and plan your roadmap in English or Roman Urdu."
        "</p>"
        "</div>"
    )


def header_html() -> str:
    """Compact brand banner with compass logo and tagline."""
    return (
        f'<div class="cc-brand">{compass_svg(44)}'
        '<div class="cc-brand-text"><h2>CareerCompass</h2>'
        "<p>AI Career Guidance • Pakistan</p></div></div>"
    )


def field_icon(field: str | None) -> str:
    """Icon for a career field (compass for unknown fields)."""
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
    """Ladder-style roadmap: one card per step, finished steps filled with accent gradient."""
    done = done or [False] * len(steps)
    items = []
    for number, step in enumerate(steps, start=1):
        finished = number - 1 < len(done) and done[number - 1]
        css = "cc-step done" if finished else "cc-step"
        mark = "✓ " if finished else ""
        items.append(f'<li class="{css}"><b>{mark}Step {number}</b><br>{html.escape(step)}</li>')
    return '<ul class="cc-ladder">' + "".join(items) + "</ul>"


def progress_fraction(done: list[bool]) -> float:
    """Share of finished roadmap steps between 0.0 and 1.0."""
    return (sum(1 for flag in done if flag) / len(done)) if done else 0.0


def field_overview_text(field: str) -> str:
    """Reply shown when a student explores a field (lists its careers)."""
    lines = [f"Here are the careers under **{field}**:"]
    for number, career in enumerate(get_careers_by_field(field), start=1):
        lines.append(f"{number}. **{career['name']}**: {career['description'].split('.')[0]}.")
    lines.append("Which one would you like to explore? Type its name.")
    return "\n".join(lines)


def brand_html() -> str:
    """Sidebar logo, name and tagline."""
    return (
        f'<div class="cc-brand">{compass_svg(40)}'
        '<div class="cc-brand-text"><h2>CareerCompass</h2>'
        "<p>Explore • Plan • Grow</p></div></div>"
    )


def hero_html(title: str = "AI Career Assistant", subtitle: str = "Ask about any career in English or Roman Urdu.") -> str:
    """Soft lavender gradient header card at the top of sub-pages."""
    return f'<div class="cc-hero"><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>'


def stat_card_html(icon: str, title: str, value: str, sub: str = "") -> str:
    """Clean white dashboard stat card."""
    icon_prefix = f"{html.escape(icon)} " if icon else ""
    return (
        '<div class="cc-stat">'
        f'<div class="t">{icon_prefix}{html.escape(title)}</div>'
        f'<div class="v">{html.escape(value)}</div>'
        f'<div class="s">{html.escape(sub)}</div></div>'
    )


def picks_html(picks: list[dict[str, Any]]) -> str:
    """'Top picks for you': the latest quiz matches with a gradient progress bar."""
    rows = []
    for item in picks:
        pct = max(0.0, min(100.0, float(item.get("match_percentage", 0))))
        rows.append(
            f'<div class="cc-pick"><b>{html.escape(str(item.get("name", "")))}</b> — {pct:.0f}%'
            f'<div class="cc-bar"><div style="width:{pct:.0f}%"></div></div></div>'
        )
    return '<div class="cc-panel"><h4>Top Career Matches</h4>' + "".join(rows) + "</div>"


def typing_indicator_html(label: str = "CareerCompass is preparing your guidance...") -> str:
    """Subtle typing/loading indicator pill."""
    return f'<div class="cc-typing"><span>● ● ●</span><span>{html.escape(label)}</span></div>'


def suggested_followups(
    career_id: str | None = None,
    field: str | None = None,
    last_intent: str | None = None,
) -> list[str]:
    """Context-aware follow-up chips shown below the latest assistant reply."""
    if career_id:
        career = get_career_by_id(career_id)
        name = career["name"].split("(")[0].strip() if career else "this career"
        candidates = [
            ("salary", f"What is the salary of {name}?"),
            ("roadmap", f"Show roadmap for {name}"),
            ("skill_gap", f"What skills are needed for {name}?"),
            ("abroad_scope", f"Abroad scope for {name}"),
            ("certifications", f"Exams & certifications for {name}"),
        ]
        filtered = [prompt for tag, prompt in candidates if tag != last_intent]
        return filtered[:3]
    if field:
        careers = get_careers_by_field(field)
        return [f"Tell me about {c['name'].split('(')[0].strip()}" for c in careers[:3]]
    return SUGGESTIONS[:3]


def extract_pakistan_university_info() -> dict[str, dict[str, list[str]]]:
    """Aggregate Pakistan entry tests, certifications, and higher-study paths per field from careers.json."""
    grouped: dict[str, dict[str, list[str]]] = {}
    for field in get_all_fields():
        exams: list[str] = []
        degrees_and_scholarships: list[str] = []
        for career in get_careers_by_field(field):
            for item in career.get("certifications_and_exams", []):
                if item not in exams:
                    exams.append(item)
            for item in career.get("higher_study_options", []):
                if item not in degrees_and_scholarships:
                    degrees_and_scholarships.append(item)
        grouped[field] = {
            "exams_and_bodies": exams,
            "degrees_and_scholarships": degrees_and_scholarships,
        }
    return grouped


def format_chat_time(iso_text: str) -> str:
    """'2026-12-04T16:22:05' -> '4 Dec, 4:22 PM' (falls back to the original text)."""
    try:
        moment = datetime.fromisoformat(iso_text)
    except (TypeError, ValueError):
        return str(iso_text)
    return f"{moment.day} {moment:%b}, {moment.hour % 12 or 12}:{moment:%M} {moment:%p}"
