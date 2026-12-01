import pytest

from evaluators.evaluation_report import evaluate_keyword_coverage


def test_keyword_coverage_is_case_insensitive():
    report = evaluate_keyword_coverage(
        response="Customers may RETURN products within 30 days.",
        required_keywords=["return", "30 days"],
    )

    assert report["passed"] is True
    assert report["raw_score"] == 1.0
    assert report["missing_keywords"] == []


def test_keyword_coverage_reports_partial_matches():
    report = evaluate_keyword_coverage(
        response="Customers can return products.",
        required_keywords=["return", "delivery"],
    )

    assert report["passed"] is False
    assert report["raw_score"] == pytest.approx(0.5)
    assert report["matched_keywords"] == ["return"]
    assert report["missing_keywords"] == ["delivery"]
