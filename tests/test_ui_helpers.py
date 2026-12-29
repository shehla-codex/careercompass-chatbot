"""
tests/test_ui_helpers.py
------------------------
Tests for the Streamlit-free UI helpers in ``chatbot/ui_helpers.py``.
"""

from chatbot.matcher import get_all_fields
from chatbot.ui_helpers import (
    CATEGORY_CHIPS,
    CSS,
    LAVENDER,
    NAV_ITEMS,
    PERIWINKLE,
    PURPLE_ACCENT,
    QUICK_ACTIONS,
    SUGGESTIONS,
    ai_orb_html,
    brand_html,
    compass_svg,
    confidence_label,
    dashboard_hero_html,
    explanation_rows,
    extract_pakistan_university_info,
    field_icon,
    field_overview_text,
    format_chat_time,
    header_html,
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


def test_every_career_field_has_its_own_icon():
    icons = [field_icon(field) for field in get_all_fields()]
    assert len(icons) == 10
    assert len(set(icons)) == 10
    assert "🧭" not in icons


def test_unknown_or_missing_field_gets_the_compass_icon():
    assert field_icon("Space Travel") == "🧭"
    assert field_icon(None) == "🧭"


def test_theme_uses_pastel_lavender_periwinkle_and_purple_accent():
    css_lower = CSS.lower()
    assert PURPLE_ACCENT.lower() in css_lower
    assert PERIWINKLE.lower() in css_lower
    assert LAVENDER.lower() in css_lower
    assert PURPLE_ACCENT.lower() in compass_svg().lower()


def test_compass_logo_is_valid_looking_svg_with_requested_size():
    svg = compass_svg(80)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'width="80"' in svg and 'height="80"' in svg


def test_ai_orb_and_dashboard_hero_render_cleanly():
    orb = ai_orb_html(90)
    assert "cc-orb" in orb and "width:90px;height:90px;" in orb
    dash = dashboard_hero_html("Welcome back, <Sara>")
    assert "AI Career Assistant" in dash
    assert "cc-orb" in dash
    assert "&lt;Sara&gt;" in dash


def test_header_contains_name_and_logo():
    page = header_html()
    assert "CareerCompass" in page
    assert "<svg" in page


def test_to_markdown_keeps_single_line_breaks_visible():
    assert to_markdown("line one\nline two") == "line one  \nline two"
    assert to_markdown("para one\n\npara two") == "para one\n\npara two"
    assert to_markdown("") == ""


def test_confidence_label_levels():
    assert confidence_label(0.82) == "High (82%)"
    assert confidence_label(0.45) == "Medium (45%)"
    assert confidence_label(0.1) == "Low (10%)"
    assert confidence_label(5) == "High (100%)"


def test_explanation_rows_limits_and_handles_missing_data():
    explanation = {"top_features": [("salary", 0.9), ("tankhwah", 0.5), ("kitni", 0.3)]}
    assert explanation_rows(explanation, limit=2) == [("salary", 0.9), ("tankhwah", 0.5)]
    assert explanation_rows(None) == []
    assert explanation_rows({"top_features": []}) == []


def test_roadmap_ladder_numbers_steps_and_marks_finished_ones():
    html_text = roadmap_ladder_html(["Learn Python", "Build projects", "Apply"], [True, False, False])
    assert html_text.count("<li") == 3
    assert "Step 1" in html_text and "Step 3" in html_text
    assert html_text.count("cc-step done") == 1
    assert "✓ Step 1" in html_text


def test_roadmap_ladder_escapes_html_in_steps():
    html_text = roadmap_ladder_html(["Use <script>alert(1)</script>"])
    assert "<script>" not in html_text
    assert "&lt;script&gt;" in html_text


def test_progress_fraction():
    assert progress_fraction([]) == 0.0
    assert progress_fraction([True, False, True, False]) == 0.5
    assert progress_fraction([True, True]) == 1.0


def test_suggestions_and_followups_are_context_aware():
    assert len(SUGGESTIONS) >= 4
    followups = suggested_followups("software-engineer", "Computer Science/IT/AI", "salary")
    assert len(followups) == 3
    assert all("salary" not in item.lower() for item in followups)
    field_followups = suggested_followups(None, "Law", None)
    assert len(field_followups) == 3


def test_field_overview_lists_the_careers_of_that_field():
    text = field_overview_text("Law")
    assert "**Law**" in text
    assert text.count("\n") >= 2
    assert "Which one would you like to explore" in text


def test_dark_theme_has_its_own_colours_and_unknown_theme_falls_back_to_light():
    light, dark = theme_css("light"), theme_css("dark")
    assert "--bg:#F7F5FC" in light and "--bg:#101223" in dark
    assert light != dark
    assert theme_css("neon") == light


def test_both_themes_style_the_chat_input_sidebar_and_mobile():
    for theme in ("light", "dark"):
        css = theme_css(theme)
        assert "stChatInput" in css and "stSidebar" in css
        assert "@media (max-width: 768px)" in css
        assert css.startswith("<style>") and css.rstrip().endswith("</style>")


def test_sidebar_menu_has_all_ten_saas_pages_in_order():
    assert [key for key, _, _ in NAV_ITEMS] == [
        "dashboard",
        "assessment",
        "chat",
        "roadmap",
        "explore",
        "universities",
        "compare",
        "saved",
        "training",
        "settings",
    ]
    assert len(QUICK_ACTIONS) == 4


def test_category_chips_point_to_real_fields():
    fields = set(get_all_fields())
    for _, _, kind, value in CATEGORY_CHIPS:
        assert kind in {"career", "field"}
        if kind == "field":
            assert value in fields


def test_extract_pakistan_university_info_covers_all_10_fields():
    info = extract_pakistan_university_info()
    assert set(info.keys()) == set(get_all_fields())
    assert any("ECAT" in item or "NET" in item for item in info["Electrical Engineering"]["exams_and_bodies"])
    assert any("MDCAT" in item for item in info["Medical & Pharmacy"]["exams_and_bodies"])


def test_brand_stat_hero_typing_and_picks_escape_html():
    assert "CareerCompass" in brand_html() and "<svg" in brand_html()
    card = stat_card_html("✦", "Best <match>", "A & B", "sub")
    assert "&lt;match&gt;" in card and "A &amp; B" in card
    assert "&lt;b&gt;" in hero_html("<b>Hi</b>", "x")
    assert "&lt;tag&gt;" in typing_indicator_html("Thinking <tag>")
    page = picks_html([{"name": "Software Engineer", "match_percentage": 37.0}, {"name": "X", "match_percentage": 250}])
    assert page.count("cc-bar") == 2
    assert "width:37%" in page and "width:100%" in page


def test_chat_time_is_friendly_and_bad_input_is_kept():
    assert format_chat_time("2026-12-04T16:22:05") == "4 Dec, 4:22 PM"
    assert format_chat_time("2026-12-24T00:05:00") == "24 Dec, 12:05 AM"
    assert format_chat_time("not a date") == "not a date"
