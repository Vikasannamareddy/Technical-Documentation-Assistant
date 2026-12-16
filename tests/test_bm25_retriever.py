from unittest.mock import MagicMock,patch
from types import SimpleNamespace
import pytest
from app.retrieval.bm25_document import BM25Document
from app.retrieval.bm25_index import BM25Index
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.retrieved_document import RetrievedDocument
MODULE="app.retrieval.bm25_retriever"
@pytest.fixture
def documents():
    return [
        BM25Document(
            "D1",
            "Python functions and classes",
            {"framework":"python","source":"python-docs","topic":"functions"}
        ),
        BM25Document(
            "D2",
            "FastAPI HTTPException status_code",
            {"framework":"fastapi","source":"fastapi-docs","topic":"error_handling"}
        ),
        BM25Document(
            "D3",
            "FastAPI CORSMiddleware allow_origins",
            {"framework":"fastapi","source":"fastapi-docs","topic":"cors"}
        )
    ]
@pytest.fixture
def vector_store():
    store=MagicMock()
    store.collection_name="technical_documentation_v2"
    return store
@pytest.fixture
def dependencies(documents):
    with patch(f"{MODULE}.QdrantCorpusLoader") as loader_class:
        with patch(f"{MODULE}.get_collection_fingerprint") as fingerprint:
            loader=loader_class.return_value
            loader.load_documents.return_value=documents
            loader.last_load_latency=0.01
            loader.last_batch_count=1
            fingerprint.return_value="fingerprint-v1"
            yield loader,fingerprint
@pytest.fixture
def retriever(vector_store,dependencies):
    return BM25Retriever(vector_store)
@pytest.fixture
def initialized_retriever(retriever):
    retriever.initialize()
    return retriever
def test_initialization_state(retriever):
    assert not retriever.is_initialized
    assert retriever.collection_fingerprint is None
def test_default_top_k(retriever):
    assert retriever.default_top_k>0
def test_custom_index(vector_store,dependencies):
    index=BM25Index(k1=1.5,b=0.5)
    retriever=BM25Retriever(vector_store,index=index)
    assert retriever.index is index
    retriever.initialize()
    assert retriever.index.k1==1.5
    assert retriever.index.b==0.5
def test_invalid_default_top_k(vector_store,dependencies):
    settings=SimpleNamespace(BM25_TOP_K=0)
    with patch(f"{MODULE}.get_settings",return_value=settings):
        with pytest.raises(ValueError,match="BM25_TOP_K"):
            BM25Retriever(vector_store)
def test_initialize(retriever,dependencies):
    loader,fingerprint=dependencies
    retriever.initialize()
    assert retriever.is_initialized
    assert retriever.index.total_documents==3
    assert retriever.collection_fingerprint=="fingerprint-v1"
    loader.load_documents.assert_called_once()
    assert fingerprint.call_count==2
def test_initialize_only_once(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    initialized_retriever.initialize()
    loader.load_documents.assert_called_once()
def test_force_rebuild(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    initialized_retriever.initialize(force_rebuild=True)
    assert loader.load_documents.call_count==2
def test_retrieve_before_initialization(retriever):
    with pytest.raises(RuntimeError,match="not initialized"):
        retriever.retrieve("Python")
def test_retrieve_documents(initialized_retriever):
    results=initialized_retriever.retrieve("HTTPException")
    assert results
    assert results[0].chunk_id=="D2"
    assert isinstance(results[0],RetrievedDocument)
def test_retrieval_metadata(initialized_retriever):
    result=initialized_retriever.retrieve("HTTPException")[0]
    assert result.metadata["retrieval_method"]=="bm25"
    assert result.metadata["framework"]=="fastapi"
def test_retrieve_top_k(initialized_retriever):
    results=initialized_retriever.retrieve("FastAPI",top_k=1)
    assert len(results)==1
def test_default_top_k_forwarded(initialized_retriever):
    with patch.object(initialized_retriever.index,"search",return_value=[]) as search:
        initialized_retriever.retrieve("Python")
        assert search.call_args.kwargs["top_k"]==initialized_retriever.default_top_k
def test_framework_filter(initialized_retriever):
    results=initialized_retriever.retrieve("Python FastAPI",framework="python")
    assert [result.chunk_id for result in results]==["D1"]
def test_source_filter(initialized_retriever):
    results=initialized_retriever.retrieve("Python FastAPI",source="fastapi-docs")
    assert {result.chunk_id for result in results}=={"D2","D3"}
def test_topic_filter(initialized_retriever):
    results=initialized_retriever.retrieve("FastAPI",topic="cors")
    assert [result.chunk_id for result in results]==["D3"]
def test_no_matching_documents(initialized_retriever):
    assert initialized_retriever.retrieve("biryani")==[]
def test_invalid_query(initialized_retriever):
    with pytest.raises(ValueError):
        initialized_retriever.retrieve("")
def test_invalid_top_k(initialized_retriever):
    with pytest.raises(ValueError):
        initialized_retriever.retrieve("Python",top_k=0)
def test_stale_before_initialization(retriever):
    assert retriever.is_stale()
def test_index_is_not_stale(initialized_retriever):
    assert not initialized_retriever.is_stale()
def test_index_is_stale(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    fingerprint.return_value="fingerprint-v2"
    assert initialized_retriever.is_stale()
def test_refresh_unchanged_index(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    assert initialized_retriever.refresh() is False
    loader.load_documents.assert_called_once()
def test_refresh_changed_index(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    fingerprint.return_value="fingerprint-v2"
    loader.load_documents.return_value=[
        BM25Document("NEW","Docker containers")
    ]
    assert initialized_retriever.refresh() is True
    assert initialized_retriever.collection_fingerprint=="fingerprint-v2"
    assert initialized_retriever.index.total_documents==1
    assert initialized_retriever.retrieve("Docker")[0].chunk_id=="NEW"
def test_refresh_uninitialized_index(retriever):
    assert retriever.refresh() is True
    assert retriever.is_initialized
def test_corpus_changed_during_initialization(retriever,dependencies):
    loader,fingerprint=dependencies
    fingerprint.side_effect=["fingerprint-v1","fingerprint-v2"]
    with pytest.raises(RuntimeError,match="corpus changed"):
        retriever.initialize()
    assert not retriever.is_initialized
def test_failed_refresh_preserves_old_index(initialized_retriever,dependencies):
    loader,fingerprint=dependencies
    fingerprint.side_effect=["fingerprint-v2","fingerprint-v3"]
    with pytest.raises(RuntimeError,match="corpus changed"):
        initialized_retriever.initialize(force_rebuild=True)
    assert initialized_retriever.is_initialized
    assert initialized_retriever.collection_fingerprint=="fingerprint-v1"
    assert initialized_retriever.retrieve("Python")[0].chunk_id=="D1"
def test_corpus_loader_failure(retriever,dependencies):
    loader,fingerprint=dependencies
    loader.load_documents.side_effect=RuntimeError("Loading failed")
    with pytest.raises(RuntimeError,match="Loading failed"):
        retriever.initialize()
    assert not retriever.is_initialized
def test_empty_corpus(retriever,dependencies):
    loader,fingerprint=dependencies
    loader.load_documents.return_value=[]
    with pytest.raises(ValueError):
        retriever.initialize()
def test_statistics_before_initialization(retriever):
    with pytest.raises(RuntimeError,match="not initialized"):
        retriever.get_statistics()
def test_statistics(initialized_retriever):
    statistics=initialized_retriever.get_statistics()
    assert statistics["total_documents"]==3
    assert statistics["collection_name"]=="technical_documentation_v2"
    assert statistics["collection_fingerprint"]=="fingerprint-v1"
    assert statistics["retrieval_method"]=="bm25"
    assert statistics["initialization_latency_seconds"]>=0
    assert statistics["corpus_load_batches"]==1
    assert statistics["corpus_load_latency_seconds"]==0.01
