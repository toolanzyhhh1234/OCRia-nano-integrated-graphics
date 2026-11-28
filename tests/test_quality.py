from ocria_igpu.data import category, select_cases
from ocria_igpu.quality import normalise, plain_text, rate, score_case


def test_markdown_to_plain_text_keeps_printed_text_and_drops_image_descriptions():
    source = "## Heading\n**Bold** [link](https://example.com)\n![A chart](chart.png)\n- item"
    assert normalise(plain_text(source)) == "Heading Bold link item"


def test_normalise_unicode_and_whitespace():
    assert normalise("  ＡＢ\ncafé\t42 ") == "AB café 42"


def test_score_case_reports_exact_match():
    result = score_case("Hello **world**", "Hello world")
    assert result["cer"] == 0
    assert result["wer"] == 0


def test_score_case_reports_edits():
    result = score_case("abcd", "aXYd")
    assert result["cer"] == 0.5
    assert result["character_totals"] == {
        "hits": 2,
        "substitutions": 2,
        "deletions": 0,
        "insertions": 0,
    }


def test_empty_references_do_not_divide_by_zero():
    assert rate({"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 0}) == 0
    assert rate({"hits": 0, "substitutions": 0, "deletions": 0, "insertions": 1}) == 1


def test_case_selection_is_stratified_and_deterministic():
    rows = [
        {"id": f"text/{name}__{index}"}
        for name in ("text_simple", "text_ocr")
        for index in range(5)
    ]
    selected = select_cases(rows, per_category=2, seed=42)
    assert selected == select_cases(rows, per_category=2, seed=42)
    assert len(selected) == 4
    assert {category(row["id"]) for row in selected} == {"text_simple", "text_ocr"}
