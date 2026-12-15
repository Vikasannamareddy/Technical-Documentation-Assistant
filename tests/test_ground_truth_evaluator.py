
import pytest
from unittest.mock import Mock
from app.evaluation.dataset import EvaluationQuery
from app.evaluation.ground_truth import QueryGroundTruth,RelevanceJudgment
from app.evaluation.ground_truth_evaluator import GroundTruthEvaluator
from app.retrieval.retrieved_document import RetrievedDocument
@pytest.fixture
def embedder():
    model=Mock()
    model.dimensions=384
    model.model_name="test_model"
    model.embed_text.return_value=[0.1]*384
    return model
@pytest.fixture
def vector_store():
    store=Mock()
    store.dimensions=384
    store.embedding_model="test_model"
    store.collection_name="test_collection"
    store.count_points.return_value=100
    store.search.return_value=[
        RetrievedDocument("a","Python function explanation",0.9,{"source":"source_a"}),
        RetrievedDocument("b","Unrelated content",0.7,{"source":"source_b"}),
        RetrievedDocument("c","Function example",0.6,{"source":"source_c"})
    ]
    return store
@pytest.fixture
def evaluator(embedder,vector_store):
    return GroundTruthEvaluator(
        embedder=embedder,
        vector_store=vector_store,
        collection_fingerprint="test_fingerprint",
        k_values=[1,3]
    )
@pytest.fixture
def query():
    return EvaluationQuery(
        query_id="PY01",
        query="How do Python functions work?",
        framework="python",
        expected_topic="control_flow_and_functions",
        keyword_groups=(("function",),),
        answerable=True
    )
@pytest.fixture
def ood_query():
    return EvaluationQuery(
        query_id="OOD01",
        query="How do I cook biryani?",
        framework="other",
        expected_topic="",
        keyword_groups=(),
        answerable=False
    )
@pytest.fixture
def ground_truth(query):
    return QueryGroundTruth(
        query_id=query.query_id,
        query=query.query,
        answerable=True,
        judgments=[
            RelevanceJudgment(query.query_id,"a",3,"source_a"),
            RelevanceJudgment(query.query_id,"b",0,"source_b"),
            RelevanceJudgment(query.query_id,"c",2,"source_c")
        ]
    )
def test_evaluator_initialization(evaluator):
    assert evaluator.k_values==[1,3]
    assert evaluator.max_k==3
def test_dimension_mismatch(embedder,vector_store):
    vector_store.dimensions=768
    with pytest.raises(ValueError):
        GroundTruthEvaluator(embedder,vector_store,"fingerprint")
def test_model_mismatch(embedder,vector_store):
    vector_store.embedding_model="different_model"
    with pytest.raises(ValueError):
        GroundTruthEvaluator(embedder,vector_store,"fingerprint")
@pytest.mark.parametrize("k_values",[[],[0],[-1],[1,0]])
def test_invalid_k_values(embedder,vector_store,k_values):
    with pytest.raises(ValueError):
        GroundTruthEvaluator(embedder,vector_store,"fingerprint",k_values)
def test_complete_annotations(evaluator,query,ground_truth):
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    assert result.evaluation_status=="evaluated"
    assert result.annotation_complete is True
    assert result.annotated_candidate_count==3
def test_missing_annotations(evaluator,query):
    result=evaluator.evaluate_query(query,None,{"a","b","c"})
    assert result.evaluation_status=="missing_annotations"
    assert result.metrics=={}
def test_incomplete_annotations(evaluator,query,ground_truth):
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c","d"})
    assert result.evaluation_status=="incomplete_annotations"
    assert result.annotation_complete is False
    assert result.metrics=={}
def test_allow_partial_annotations(embedder,vector_store,query,ground_truth):
    evaluator=GroundTruthEvaluator(
        embedder,
        vector_store,
        "fingerprint",
        [1,3],
        allow_partial=True
    )
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c","d"})
    assert result.evaluation_status=="evaluated_partial"
    assert result.metrics
def test_no_known_relevant_chunks(evaluator,query):
    annotation=QueryGroundTruth(
        query.query_id,
        query.query,
        True,
        [RelevanceJudgment(query.query_id,"a",0,"source")]
    )
    result=evaluator.evaluate_query(query,annotation,{"a"})
    assert result.evaluation_status=="no_known_relevant_chunks"
    assert result.metrics=={}
def test_ood_query(evaluator,ood_query):
    result=evaluator.evaluate_query(ood_query,None,{"a","b","c"})
    assert result.evaluation_status=="out_of_domain"
    assert result.metrics=={}
def test_ranking_metrics(evaluator,query,ground_truth):
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    metrics=result.metrics[3]
    assert metrics.precision==pytest.approx(2/3)
    assert metrics.recall==1.0
    assert metrics.reciprocal_rank==1.0
    assert metrics.judgment_coverage==1.0
def test_multiple_k_values(evaluator,query,ground_truth):
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    assert set(result.metrics)=={1,3}
    assert result.metrics[1].precision==1.0
    assert result.metrics[1].recall==0.5
def test_single_search_per_query(evaluator,query,ground_truth,vector_store):
    evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    vector_store.search.assert_called_once()
    assert vector_store.search.call_args.kwargs["top_k"]==3
def test_single_embedding_per_query(evaluator,query,ground_truth,embedder):
    evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    embedder.embed_text.assert_called_once_with(query.query)
def test_unjudged_chunk(evaluator,query,ground_truth,vector_store):
    vector_store.search.return_value=[
        RetrievedDocument("a","Relevant content",0.9,{}),
        RetrievedDocument("unknown","Unknown content",0.8,{}),
        RetrievedDocument("b","Irrelevant content",0.7,{})
    ]
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    assert result.relevance_grades==[3,None,0]
    assert result.metrics[3].judgment_coverage==pytest.approx(2/3)
def test_empty_retrieval(evaluator,query,ground_truth,vector_store):
    vector_store.search.return_value=[]
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    assert result.retrieved_ids==[]
    assert result.metrics[3].precision==0.0
    assert result.metrics[3].recall==0.0
def test_latency_measurement(evaluator,query,ground_truth):
    result=evaluator.evaluate_query(query,ground_truth,{"a","b","c"})
    assert result.embedding_latency_ms>=0
    assert result.search_latency_ms>=0
    assert result.total_latency_ms>=0
def test_query_mismatch(evaluator,query):
    annotation=QueryGroundTruth(query.query_id,"Different question",True)
    with pytest.raises(ValueError):
        evaluator.evaluate_query(query,annotation,{"a"})
def test_benchmark_aggregation(evaluator,query,ood_query,ground_truth):
    report=evaluator.evaluate(
        queries=[query,ood_query],
        ground_truth=[ground_truth],
        candidate_pool={
            "PY01":{"a","b","c"},
            "OOD01":{"a","b","c"}
        }
    )
    assert report.total_queries==2
    assert report.answerable_queries==1
    assert report.out_of_domain_queries==1
    assert report.evaluated_queries==1
    assert report.excluded_queries==0
    assert report.aggregate_metrics[3]["mean_recall"]==1.0
def test_no_eligible_queries(evaluator,query):
    report=evaluator.evaluate([query],[],{"PY01":{"a"}})
    assert report.evaluated_queries==0
    assert report.excluded_queries==1
    assert report.aggregate_metrics=={}
def test_annotation_progress(evaluator,query,ground_truth):
    report=evaluator.evaluate(
        [query],
        [ground_truth],
        {"PY01":{"a","b","c","d"}}
    )
    assert report.annotation_metrics["annotation_progress"]==0.75
def test_ood_threshold_analysis(evaluator,query,ood_query,ground_truth):
    report=evaluator.evaluate(
        [query,ood_query],
        [ground_truth],
        {"PY01":{"a","b","c"},"OOD01":{"a","b","c"}}
    )
    analysis=report.out_of_domain_metrics
    assert analysis["technical_query_count"]==1
    assert analysis["ood_query_count"]==1
    assert len(analysis["threshold_analysis"])==6
    assert analysis["threshold_analysis"][0]["ood_false_acceptance_rate"]==1.0
def test_empty_evaluation_dataset(evaluator):
    with pytest.raises(ValueError):
        evaluator.evaluate([],[],{})
def test_duplicate_evaluation_queries(evaluator,query):
    with pytest.raises(ValueError):
        evaluator.evaluate([query,query],[],{})
