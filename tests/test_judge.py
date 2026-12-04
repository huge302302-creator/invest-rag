import pytest

from invest_rag.observability.judge import (
    build_user,
    cohens_kappa,
    parse_scores,
    self_preference_risk,
)


def test_parse_scores_accepts_valid_and_normalizes():
    raw = '{"correctness":2,"grounding":1,"scope_units_period":"NA","refusal":0,"notes":"依据引文1"}'
    assert parse_scores(raw) == {"correctness": "2", "grounding": "1", "scope_units_period": "NA",
                                 "refusal": "0", "notes": "依据引文1"}


def test_parse_scores_strips_code_fence():
    raw = '```json\n{"correctness":2,"grounding":2,"scope_units_period":2,"refusal":"NA","notes":"x"}\n```'
    assert parse_scores(raw)["correctness"] == "2"


def test_parse_scores_rejects_out_of_range():
    raw = '{"correctness":3,"grounding":1,"scope_units_period":1,"refusal":1,"notes":"x"}'
    with pytest.raises(ValueError):
        parse_scores(raw)


def test_parse_scores_rejects_missing_dimension():
    raw = '{"correctness":2,"grounding":1,"scope_units_period":1,"notes":"x"}'
    with pytest.raises(ValueError):
        parse_scores(raw)


def test_cohens_kappa_perfect_agreement():
    pairs = [("2", "2"), ("1", "1"), ("0", "0"), ("2", "2")]
    assert cohens_kappa(pairs) == 1.0


def test_cohens_kappa_chance_level_is_zero():
    # judge=[2,2,0,0] human=[2,0,2,0]：观测一致 0.5，偶然一致 0.5，kappa=0
    pairs = [("2", "2"), ("2", "0"), ("0", "2"), ("0", "0")]
    assert cohens_kappa(pairs) == 0.0


def test_cohens_kappa_empty_and_no_variation():
    assert cohens_kappa([]) is None
    assert cohens_kappa([("2", "2"), ("2", "2")]) == 1.0


def test_self_preference_risk():
    assert self_preference_risk("deepseek-flash", "deepseek-flash") is True
    assert self_preference_risk("deepseek-chat", "deepseek-flash") is True
    assert self_preference_risk("gpt-4o", "deepseek-flash") is False
    assert self_preference_risk(None, "deepseek-flash") is None


def test_build_user_includes_question_answer_and_citations():
    case = {"question": "Q", "status": "answered", "answer": "A",
            "citations": [{"citation": 1, "company": "甲", "period": "2024", "page": 3,
                           "title": "T", "excerpt": "E"}]}
    payload = build_user(case)
    assert '"question": "Q"' in payload and '"answer": "A"' in payload and '"excerpt": "E"' in payload
