import pytest
from unittest.mock import MagicMock
from app.evaluation.dataset import EvaluationQuery,get_evaluation_queries
from app.evaluation.retrieval_evaluator import RetrievalEvaluator,is_relevant
from app.retrieval.retrieved_document import RetrievedDocument
@pytest.fixture
def query():
    return EvaluationQuery("PY01","How do Python functions work?","python","functions",(("def ",),("function",)))
@pytest.fixture
def relevant_document():
    return RetrievedDocument(
        chunk_id="chunk-1",
        page_content="Use def to define a Python function.",
        score=0.85,
        metadata={"framework":"python","source":"https://docs.python.org/"}
    )
@pytest.fixture
def irrelevant_document():
    return RetrievedDocument(
        chunk_id="chunk-2",
        page_content="Python lists contain multiple elements.",
        score=0.45,
        metadata={"framework":"python","source":"https://docs.python.org/"}
    )
@pytest.fixture
def evaluator(relevant_document,irrelevant_document):
    store=MagicMock()
    store.collection_name="test_collection"
    store.count_points.return_value=100
    store.search.return_value=[relevant_document,irrelevant_document]
    return RetrievalEvaluator(store)
def test_dataset_size():
    assert len(get_evaluation_queries())==25
def test_answerable_dataset_size():
    assert len(get_evaluation_queries(True))==20
def test_out_of_domain_dataset_size():
    assert len(get_evaluation_queries(False))==5
def test_unique_query_ids():
    ids=[query.query_id for query in get_evaluation_queries()]
    assert len(ids)==len(set(ids))
def test_nonempty_queries():
    assert all(query.query.strip() for query in get_evaluation_queries())
def test_relevant_document(query,relevant_document):
    assert is_relevant(query,relevant_document)
def test_irrelevant_document(query,irrelevant_document):
    assert not is_relevant(query,irrelevant_document)
def test_wrong_framework(query,relevant_document):
    relevant_document.metadata["framework"]="fastapi"
    assert not is_relevant(query,relevant_document)
def test_case_insensitive_relevance(query,relevant_document):
    relevant_document.page_content=relevant_document.page_content.upper()
    assert is_relevant(query,relevant_document)
def test_baseline_python_source_inference(query,relevant_document):
    relevant_document.metadata.pop("framework")
    assert is_relevant(query,relevant_document)
def test_baseline_fastapi_source_inference(relevant_document):
    query=EvaluationQuery("FA01","What is FastAPI?","fastapi","introduction",(("fastapi",),))
    relevant_document.metadata={"source":"https://fastapi.tiangolo.com/"}
    relevant_document.page_content="FastAPI is a web framework."
    assert is_relevant(query,relevant_document)
def test_unknown_source(query,relevant_document):
    relevant_document.metadata={"source":"https://example.com/"}
    assert not is_relevant(query,relevant_document)
def test_out_of_domain_relevance(relevant_document):
    query=EvaluationQuery("OOD01","How do I cook rice?","other","",(),False)
    assert not is_relevant(query,relevant_document)
def test_empty_keyword_groups(relevant_document):
    query=EvaluationQuery("PY02","Python question","python","functions",())
    assert not is_relevant(query,relevant_document)
def test_keyword_group_alternatives(relevant_document):
    query=EvaluationQuery("PY03","Python function","python","functions",(("def ","define"),("function","method")))
    assert is_relevant(query,relevant_document)
def test_evaluate_query(evaluator,query):
    result=evaluator.evaluate_query(query,[0.1]*384)
    assert result.query_id==query.query_id
    assert result.relevance==[True,False]
    assert result.scores==[0.85,0.45]
def test_query_vector_forwarding(evaluator,query):
    vector=[0.1]*384
    evaluator.evaluate_query(query,vector)
    evaluator.vector_store.search.assert_called_once_with(query_vector=vector,top_k=5)
def test_result_chunk_ids(evaluator,query):
    result=evaluator.evaluate_query(query,[0.1]*384)
    assert result.chunk_ids==["chunk-1","chunk-2"]
def test_content_previews(evaluator,query):
    result=evaluator.evaluate_query(query,[0.1]*384)
    assert len(result.content_previews)==2
    assert "Python function" in result.content_previews[0]
def test_empty_retrieval(evaluator,query):
    evaluator.vector_store.search.return_value=[]
    result=evaluator.evaluate_query(query,[0.1]*384)
    assert result.relevance==[]
    assert result.scores==[]
def test_collection_evaluation(evaluator,query):
    result=evaluator.evaluate([query],{query.query_id:[0.1]*384})
    assert result.collection_name=="test_collection"
    assert result.total_points==100
    assert result.total_queries==1
    assert result.hit_rate_at_1==1.0
    assert result.hit_rate_at_5==1.0
    assert result.mrr_at_5==1.0
    assert result.precision_at_5==0.2
def test_empty_evaluation_dataset(evaluator):
    with pytest.raises(ValueError,match="cannot be empty"):
        evaluator.evaluate([],{})
def test_out_of_domain_excluded_from_metrics(evaluator,query):
    ood=EvaluationQuery("OOD01","How do I cook rice?","other","",(),False)
    vectors={query.query_id:[0.1]*384,ood.query_id:[0.2]*384}
    result=evaluator.evaluate([query,ood],vectors)
    assert result.answerable_queries==1
    assert result.out_of_domain_queries==1
    assert result.hit_rate_at_5==1.0
    assert result.average_ood_score==0.85
def test_collection_validation(evaluator,query):
    evaluator.evaluate([query],{query.query_id:[0.1]*384})
    evaluator.vector_store.validate_collection.assert_called_once()
def test_missing_query_vector(evaluator,query):
    with pytest.raises(KeyError):
        evaluator.evaluate([query],{})
def test_latency_measurement(evaluator,query):
    result=evaluator.evaluate([query],{query.query_id:[0.1]*384})
    assert result.average_latency>=0
    assert result.p95_latency>=0
