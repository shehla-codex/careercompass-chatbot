"""
tests/test_ui_helpers.py
------------------------
Tests for the Streamlit-free helpers used by the web interface (chatbot/ui_helpers.py).
"""

from chatbot.matcher import get_all_fields
from chatbot.ui_helpers import (
    BEIGE,
    CSS,
    ROYAL_BLUE,
    SUGGESTIONS,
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


def test_every_career_field_has_its_own_icon():
    icons = [field_icon(field) for field in get_all_fields()]
    assert len(icons) == 10
    assert len(set(icons)) == 10
    assert "🧭" not in icons


def test_unknown_or_missing_field_gets_the_compass_icon():
    assert field_icon("Space Travel") == "🧭"
    assert field_icon(None) == "🧭"


def test_theme_uses_royal_blue_and_beige():
    assert ROYAL_BLUE.lower() in CSS.lower()
    assert BEIGE.lower() in CSS.lower()
    assert ROYAL_BLUE.lower() in compass_svg().lower()


def test_compass_logo_is_valid_looking_svg_with_requested_size():
    svg = compass_svg(80)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'width="80"' in svg and 'height="80"' in svg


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
    assert "✔ Step 1" in html_text


def test_roadmap_ladder_escapes_html_in_steps():
    html_text = roadmap_ladder_html(["Use <script>alert(1)</script>"])
    assert "<script>" not in html_text
    assert "&lt;script&gt;" in html_text


def test_progress_fraction():
    assert progress_fraction([]) == 0.0
    assert progress_fraction([True, False, True, False]) == 0.5
    assert progress_fraction([True, True]) == 1.0


def test_suggestions_are_short_and_non_empty():
    assert len(SUGGESTIONS) >= 4
    assert all(0 < len(text) < 60 for text in SUGGESTIONS)


def test_field_overview_lists_the_careers_of_that_field():
    text = field_overview_text("Law")
    assert "**Law**" in text
    assert text.count("\n") >= 2
    assert "Which one would you like to explore" in text
