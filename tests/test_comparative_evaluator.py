from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app.evaluation.comparative_evaluator import ComparativeEvaluator
from app.retrieval.retrieved_document import RetrievedDocument
def create_document(chunk_id,score=0.9):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=f"Content of {chunk_id}",
        score=score,
        metadata={"source":"technical-docs"}
    )
def create_query(query_id="Q1",answerable=True):
    return {
        "query_id":query_id,
        "query":"Python functions",
        "answerable":answerable,
        "candidates":[
            {"chunk_id":"A"},
            {"chunk_id":"B"},
            {"chunk_id":"C"},
            {"chunk_id":"D"}
        ]
    }
def create_ground_truth(query_id="Q1",answerable=True,grades=None):
    if grades is None:
        grades={"A":3,"B":2,"C":0,"D":1}
    return SimpleNamespace(
        query_id=query_id,
        query="Python functions",
        answerable=answerable,
        get_relevance_map=lambda:grades
    )
@pytest.fixture
def retrievers():
    semantic=Mock()
    semantic.retrieve.return_value=[
        create_document("A"),
        create_document("C")
    ]
    bm25=Mock()
    bm25.retrieve.return_value=[
        create_document("C"),
        create_document("B")
    ]
    hybrid=Mock()
    hybrid.retrieve.return_value=[
        create_document("A"),
        create_document("B")
    ]
    return {
        "semantic":semantic,
        "bm25":bm25,
        "hybrid":hybrid
    }
@pytest.fixture
def evaluator(retrievers):
    return ComparativeEvaluator(
        retrievers=retrievers,
        k_values=[1,2]
    )
def test_default_k_values(retrievers):
    evaluator=ComparativeEvaluator(retrievers)
    assert evaluator.k_values==[1,3,5,10]
    assert evaluator.max_k==10
def test_k_values_sorted_and_deduplicated(retrievers):
    evaluator=ComparativeEvaluator(
        retrievers,
        k_values=[5,1,3,5]
    )
    assert evaluator.k_values==[1,3,5]
@pytest.mark.parametrize("values",[[],[0],[-1],[True],[1.5],["5"]])
def test_invalid_k_values(retrievers,values):
    with pytest.raises(ValueError):
        ComparativeEvaluator(
            retrievers,
            k_values=values
        )
def test_empty_retrievers():
    with pytest.raises(ValueError):
        ComparativeEvaluator({})
def test_invalid_retriever():
    with pytest.raises(TypeError):
        ComparativeEvaluator({"invalid":object()})
def test_invalid_retriever_name():
    with pytest.raises(ValueError):
        ComparativeEvaluator({"":Mock()})
def test_percentile():
    result=ComparativeEvaluator.percentile(
        [10,20,30,40,50],
        95
    )
    assert result==pytest.approx(48)
def test_percentile_single_value():
    assert ComparativeEvaluator.percentile([25],95)==25
def test_percentile_unsorted_values():
    assert ComparativeEvaluator.percentile(
        [30,10,20],
        50
    )==20
def test_percentile_empty_values():
    with pytest.raises(ValueError):
        ComparativeEvaluator.percentile([],95)
@pytest.mark.parametrize("value",[-1,101])
def test_invalid_percentile(value):
    with pytest.raises(ValueError):
        ComparativeEvaluator.percentile([10,20],value)
def test_latency_statistics(evaluator):
    result=evaluator.calculate_latency_statistics(
        [10,20,30,40,50]
    )
    assert result["mean_ms"]==30
    assert result["median_ms"]==30
    assert result["p95_ms"]==pytest.approx(48)
    assert result["min_ms"]==10
    assert result["max_ms"]==50
    assert result["sample_count"]==5
def test_empty_latency_statistics(evaluator):
    assert evaluator.calculate_latency_statistics([])=={}
def test_annotation_status(evaluator):
    result=evaluator.get_annotation_status(
        create_query(),
        create_ground_truth()
    )
    assert result["candidate_count"]==4
    assert result["annotated_count"]==4
    assert result["annotation_complete"] is True
    assert result["known_relevant_count"]==2
def test_missing_ground_truth(evaluator):
    result=evaluator.get_annotation_status(
        create_query(),
        None
    )
    assert result["annotation_complete"] is False
    assert result["known_relevant_count"]==0
def test_unknown_annotation_id(evaluator):
    ground_truth=create_ground_truth(
        grades={"UNKNOWN":3}
    )
    with pytest.raises(ValueError,match="unknown candidate"):
        evaluator.get_annotation_status(
            create_query(),
            ground_truth
        )
def test_ground_truth_query_mismatch(evaluator):
    ground_truth=create_ground_truth()
    ground_truth.query="Different query"
    with pytest.raises(ValueError,match="query mismatch"):
        evaluator.get_annotation_status(
            create_query(),
            ground_truth
        )
def test_ground_truth_answerability_mismatch(evaluator):
    with pytest.raises(ValueError,match="answerability mismatch"):
        evaluator.get_annotation_status(
            create_query(),
            create_ground_truth(answerable=False)
        )
def test_comparative_metrics(evaluator):
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    semantic=report["methods"]["semantic"]["aggregate_metrics"][2]
    bm25=report["methods"]["bm25"]["aggregate_metrics"][2]
    hybrid=report["methods"]["hybrid"]["aggregate_metrics"][2]
    assert semantic["mean_precision"]==pytest.approx(0.5)
    assert bm25["mean_precision"]==pytest.approx(0.5)
    assert hybrid["mean_precision"]==pytest.approx(1.0)
    assert semantic["mean_recall"]==pytest.approx(0.5)
    assert hybrid["mean_recall"]==pytest.approx(1.0)
    assert semantic["mrr"]==pytest.approx(1.0)
    assert bm25["mrr"]==pytest.approx(0.5)
    assert hybrid["mrr"]==pytest.approx(1.0)
    assert hybrid["mean_ndcg"]==pytest.approx(1.0)
    assert hybrid["map"]==pytest.approx(1.0)
def test_complete_benchmark_status(evaluator):
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    assert report["benchmark_status"]=="complete"
    assert report["evaluated_queries"]==1
    assert report["excluded_answerable_queries"]==0
def test_single_retrieval_call_per_method(evaluator,retrievers):
    evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    for retriever in retrievers.values():
        retriever.retrieve.assert_called_once_with(
            query="Python functions",
            top_k=2
        )
def test_strict_incomplete_annotations(evaluator):
    with pytest.raises(ValueError,match="Incomplete annotations"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth(grades={"A":3})]
        )
def test_strict_no_relevant_documents(evaluator):
    with pytest.raises(ValueError,match="No known relevant"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth(
                grades={"A":0,"B":0,"C":1,"D":0}
            )]
        )
def test_partial_evaluation(retrievers):
    evaluator=ComparativeEvaluator(
        retrievers,
        k_values=[1,2],
        allow_partial=True
    )
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth(grades={"A":3})]
    )
    assert report["benchmark_status"]=="preliminary"
    assert report["evaluated_queries"]==1
    assert report["results"][0]["evaluation_status"]=="evaluated_partial"
def test_partial_without_relevant_documents(retrievers):
    evaluator=ComparativeEvaluator(
        retrievers,
        k_values=[1,2],
        allow_partial=True
    )
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth(grades={"A":0})]
    )
    assert report["evaluated_queries"]==0
    assert report["excluded_answerable_queries"]==1
    assert report["methods"]["semantic"]["aggregate_metrics"][2] is None
def test_out_of_domain_metrics(evaluator):
    report=evaluator.evaluate(
        [create_query(answerable=False)],
        [create_ground_truth(
            answerable=False,
            grades={"A":0,"B":0,"C":0,"D":0}
        )]
    )
    assert report["evaluated_queries"]==0
    assert report["out_of_domain_queries"]==1
    metrics=report["methods"]["hybrid"]["out_of_domain_metrics"][2]
    assert metrics["nonempty_retrieval_rate"]==1
    assert metrics["irrelevant_count"]==2
    assert metrics["mean_irrelevant_count"]==2
def test_out_of_domain_unjudged_documents(retrievers):
    evaluator=ComparativeEvaluator(
        retrievers,
        k_values=[2],
        allow_partial=True
    )
    report=evaluator.evaluate(
        [create_query(answerable=False)],
        [create_ground_truth(
            answerable=False,
            grades={"A":0}
        )]
    )
    metrics=report["methods"]["hybrid"]["out_of_domain_metrics"][2]
    assert metrics["irrelevant_count"]==1
    assert metrics["unjudged_count"]==1
    assert metrics["judgment_coverage"]==0.5
def test_empty_retrieval(evaluator,retrievers):
    retrievers["semantic"].retrieve.return_value=[]
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    metrics=report["methods"]["semantic"]["aggregate_metrics"][2]
    assert metrics["mean_precision"]==0
    assert metrics["mean_recall"]==0
    assert metrics["mrr"]==0
def test_duplicate_retrieved_documents(evaluator,retrievers):
    retrievers["semantic"].retrieve.return_value=[
        create_document("A"),
        create_document("A")
    ]
    with pytest.raises(ValueError,match="Duplicate retrieved"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth()]
        )
def test_nonfinite_score(evaluator,retrievers):
    retrievers["semantic"].retrieve.return_value=[
        create_document("A",float("nan"))
    ]
    with pytest.raises(ValueError,match="Non-finite"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth()]
        )
def test_unjudged_retrieved_document(evaluator,retrievers):
    retrievers["semantic"].retrieve.return_value=[
        create_document("UNKNOWN")
    ]
    with pytest.raises(ValueError,match="Unjudged retrieved"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth()]
        )
def test_retriever_failure_propagates(evaluator,retrievers):
    retrievers["semantic"].retrieve.side_effect=RuntimeError(
        "Service unavailable"
    )
    with pytest.raises(RuntimeError,match="Service unavailable"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth()]
        )
def test_execution_order_rotation(evaluator):
    queries=[
        create_query(query_id=f"Q{i}")
        for i in range(1,4)
    ]
    annotations=[
        create_ground_truth(query_id=f"Q{i}")
        for i in range(1,4)
    ]
    report=evaluator.evaluate(
        queries,
        annotations
    )
    assert report["results"][0]["execution_order"]==[
        "semantic","bm25","hybrid"
    ]
    assert report["results"][1]["execution_order"]==[
        "bm25","hybrid","semantic"
    ]
    assert report["results"][2]["execution_order"]==[
        "hybrid","semantic","bm25"
    ]
def test_duplicate_query_ids(evaluator):
    with pytest.raises(ValueError,match="Duplicate evaluation"):
        evaluator.evaluate(
            [create_query(),create_query()],
            [create_ground_truth()]
        )
def test_empty_queries(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate([],[])
def test_unknown_ground_truth_query(evaluator):
    with pytest.raises(ValueError,match="Unknown ground truth"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth(query_id="UNKNOWN")]
        )
def test_duplicate_ground_truth_queries(evaluator):
    with pytest.raises(ValueError,match="Duplicate ground truth"):
        evaluator.evaluate(
            [create_query()],
            [create_ground_truth(),create_ground_truth()]
        )
def test_retrieval_latency_recorded(evaluator):
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    for method in report["methods"].values():
        latency=method["latency_metrics"]
        assert latency["mean_ms"]>=0
        assert latency["sample_count"]==1
def test_annotation_progress(evaluator):
    report=evaluator.evaluate(
        [create_query()],
        [create_ground_truth()]
    )
    metrics=report["annotation_metrics"]
    assert metrics["total_candidates"]==4
    assert metrics["total_annotations"]==4
    assert metrics["annotation_progress"]==1
    assert metrics["all_retrieved_documents_judged"] is True
