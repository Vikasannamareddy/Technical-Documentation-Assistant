from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app.retrieval.relevance_gate import (
    SemanticRelevanceGate,
    best_semantic_score
)
from scripts.calibrate_relevance_gate import (
    choose_threshold,
    evaluate_threshold
)
def document(score):
    return SimpleNamespace(score=score)
@pytest.fixture
def semantic():
    return Mock()
@pytest.fixture
def hybrid():
    return Mock()
@pytest.fixture
def gate(semantic,hybrid):
    return SemanticRelevanceGate(
        semantic_retriever=semantic,
        hybrid_retriever=hybrid,
        min_score=0.45
    )
def test_best_semantic_score():
    documents=[
        document(0.2),
        document(0.8),
        document(0.6)
    ]
    assert best_semantic_score(documents)==0.8
def test_empty_semantic_results():
    assert best_semantic_score([]) is None
@pytest.mark.parametrize(
    "score",
    [float("nan"),float("inf"),float("-inf")]
)
def test_invalid_semantic_score(score):
    with pytest.raises(ValueError):
        best_semantic_score([document(score)])
def test_relevant_query_accepted(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.8)]
    hybrid.retrieve.return_value=["relevant document"]
    result=gate.retrieve(
        query="Python functions",
        top_k=5
    )
    assert result==["relevant document"]
    semantic.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=1,
        source=None
    )
    hybrid.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=5,
        source=None
    )
def test_irrelevant_query_rejected(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.12)]
    result=gate.retrieve(
        query="Chicken biryani recipe",
        top_k=5
    )
    assert result==[]
    hybrid.retrieve.assert_not_called()
def test_threshold_boundary(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.45)]
    hybrid.retrieve.return_value=["document"]
    assert gate.retrieve("Python")==["document"]
def test_score_below_threshold(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.449)]
    assert gate.retrieve("Question")==[]
    hybrid.retrieve.assert_not_called()
def test_no_documents_rejected(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[]
    assert gate.retrieve("Question")==[]
    hybrid.retrieve.assert_not_called()
def test_negative_score_rejected(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(-0.2)]
    assert gate.retrieve("Question")==[]
    hybrid.retrieve.assert_not_called()
def test_default_top_k_preserved(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.8)]
    hybrid.retrieve.return_value=["document"]
    gate.retrieve("Python functions")
    hybrid.retrieve.assert_called_once_with(
        query="Python functions",
        source=None
    )
def test_source_filter_forwarded(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.9)]
    hybrid.retrieve.return_value=["document"]
    gate.retrieve(
        query="Python functions",
        top_k=3,
        source="python.html"
    )
    semantic.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=1,
        source="python.html"
    )
    hybrid.retrieve.assert_called_once_with(
        query="Python functions",
        top_k=3,
        source="python.html"
    )
@pytest.mark.parametrize(
    "threshold",
    [-1.1,1.1,float("nan"),float("inf")]
)
def test_invalid_threshold(
    semantic,
    hybrid,
    threshold
):
    with pytest.raises(ValueError):
        SemanticRelevanceGate(
            semantic,
            hybrid,
            threshold
        )
def test_invalid_semantic_retriever(hybrid):
    with pytest.raises(TypeError):
        SemanticRelevanceGate(None,hybrid,0.45)
def test_invalid_hybrid_retriever(semantic):
    with pytest.raises(TypeError):
        SemanticRelevanceGate(semantic,None,0.45)
def test_semantic_failure_propagates(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.side_effect=RuntimeError(
        "Retrieval failed"
    )
    with pytest.raises(RuntimeError):
        gate.retrieve("Python")
    hybrid.retrieve.assert_not_called()
def test_hybrid_failure_propagates(
    gate,
    semantic,
    hybrid
):
    semantic.retrieve.return_value=[document(0.8)]
    hybrid.retrieve.side_effect=RuntimeError(
        "Hybrid failure"
    )
    with pytest.raises(RuntimeError):
        gate.retrieve("Python")
def test_threshold_calibration():
    results=[
        {"in_scope":True,"score":0.8},
        {"in_scope":True,"score":0.5},
        {"in_scope":False,"score":0.2}
    ]
    assert choose_threshold(results)==pytest.approx(0.48)
def test_calibration_without_positive_queries():
    with pytest.raises(ValueError):
        choose_threshold([
            {"in_scope":False,"score":0.2}
        ])
def test_calibration_missing_positive_score():
    with pytest.raises(ValueError):
        choose_threshold([
            {"in_scope":True,"score":None}
        ])
def test_threshold_metrics():
    results=[
        {"in_scope":True,"score":0.9},
        {"in_scope":True,"score":0.3},
        {"in_scope":False,"score":0.7},
        {"in_scope":False,"score":0.1}
    ]
    metrics=evaluate_threshold(results,0.45)
    assert metrics["true_positives"]==1
    assert metrics["true_negatives"]==1
    assert metrics["false_positives"]==1
    assert metrics["false_negatives"]==1
    assert metrics["accuracy"]==0.5
    assert metrics["in_scope_retention"]==0.5
    assert metrics["out_of_domain_rejection"]==0.5