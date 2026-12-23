import pytest
from app.evaluation.answer_evaluator import (
    safe_ratio,
    expected_status,
    evaluate_status,
    summarize_answers,
    summarize_human_scores
)
def create_case(
    answerable=True,
    status="answered",
    api_called=True,
    citations=None,
    tokens=100,
    latency=500.0,
    review=None
):
    return {
        "answerable":answerable,
        "status":status,
        "api_called":api_called,
        "citations":(
            citations
            if citations is not None
            else []
        ),
        "total_tokens":tokens,
        "latency_ms":latency,
        "review":review
    }
def test_safe_ratio():
    assert safe_ratio(3,4)==0.75
def test_zero_denominator():
    assert safe_ratio(0,0) is None
@pytest.mark.parametrize(
    "answerable,status",
    [
        (True,"answered"),
        (False,"insufficient_evidence")
    ]
)
def test_expected_status(answerable,status):
    assert expected_status(answerable)==status
def test_correct_answer_status():
    case=create_case(
        answerable=True,
        status="answered"
    )
    assert evaluate_status(case)
def test_correct_abstention_status():
    case=create_case(
        answerable=False,
        status="insufficient_evidence"
    )
    assert evaluate_status(case)
def test_incorrect_abstention_status():
    case=create_case(
        answerable=True,
        status="insufficient_evidence"
    )
    assert not evaluate_status(case)
def test_incorrect_answer_status():
    case=create_case(
        answerable=False,
        status="answered"
    )
    assert not evaluate_status(case)
def test_empty_evaluation():
    summary=summarize_answers([])
    assert summary["total_queries"]==0
    assert summary["status_accuracy"] is None
def test_perfect_status_accuracy():
    cases=[
        create_case(True,"answered"),
        create_case(
            False,
            "insufficient_evidence",
            api_called=False
        )
    ]
    summary=summarize_answers(cases)
    assert summary["status_accuracy"]==1.0
def test_mixed_status_accuracy():
    cases=[
        create_case(True,"answered"),
        create_case(True,"insufficient_evidence"),
        create_case(False,"answered"),
        create_case(
            False,
            "insufficient_evidence",
            api_called=False
        )
    ]
    summary=summarize_answers(cases)
    assert summary["status_accuracy"]==0.5
    assert summary["in_scope_answer_rate"]==0.5
    assert summary["out_of_scope_abstention_rate"]==0.5
def test_failed_queries_are_counted():
    cases=[
        create_case(True,"answered"),
        create_case(True,"error")
    ]
    summary=summarize_answers(cases)
    assert summary["total_queries"]==2
    assert summary["completed_queries"]==1
    assert summary["failed_queries"]==1
    assert summary["status_accuracy"]==0.5
def test_llm_avoidance_rate():
    cases=[
        create_case(
            False,
            "insufficient_evidence",
            api_called=False
        ),
        create_case(
            False,
            "insufficient_evidence",
            api_called=True
        )
    ]
    summary=summarize_answers(cases)
    assert summary["out_of_scope_abstention_rate"]==1.0
    assert summary["out_of_scope_llm_avoidance_rate"]==0.5
def test_citation_presence():
    cases=[
        create_case(citations=[{"citation_id":"S1"}]),
        create_case(citations=[])
    ]
    summary=summarize_answers(cases)
    assert summary["citation_presence_rate"]==0.5
def test_token_usage_summary():
    cases=[
        create_case(tokens=100),
        create_case(tokens=200),
        create_case(tokens=None)
    ]
    summary=summarize_answers(cases)
    assert summary["reported_total_tokens"]==300
    assert summary["token_usage_available_count"]==2
def test_mean_latency():
    cases=[
        create_case(latency=200),
        create_case(latency=400)
    ]
    summary=summarize_answers(cases)
    assert summary["mean_latency_ms"]==300
def test_human_correctness_score():
    cases=[
        create_case(review={"correctness":2}),
        create_case(review={"correctness":1})
    ]
    summary=summarize_human_scores(cases)
    assert summary["correctness"]["mean_score"]==1.5
    assert summary["correctness"]["normalized_score"]==0.75
def test_missing_human_scores():
    cases=[
        create_case(review=None),
        create_case(review={"faithfulness":None})
    ]
    summary=summarize_human_scores(cases)
    assert summary["faithfulness"]["reviewed_count"]==0
    assert summary["faithfulness"]["mean_score"] is None
def test_zero_grade_is_included():
    cases=[
        create_case(review={"correctness":0}),
        create_case(review={"correctness":2})
    ]
    summary=summarize_human_scores(cases)
    assert summary["correctness"]["reviewed_count"]==2
    assert summary["correctness"]["mean_score"]==1.0
def test_human_review_count():
    cases=[
        create_case(review={"correctness":2}),
        create_case(review=None)
    ]
    summary=summarize_answers(cases)
    assert summary["human_reviewed_count"]==1