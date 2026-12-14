import pytest
from unittest.mock import MagicMock
from app.core.config import get_settings
from app.embeddings.embedder import EmbeddingError
from app.vector_store.qdrant_store import VectorStoreError
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.semantic_retriever import SemanticRetriever, RetrievalError
@pytest.fixture
def mock_embedder():
    embedder=MagicMock()
    embedder.dimensions=384
    embedder.model_name="sentence-transformers/all-MiniLM-L6-v2"
    embedder.embed_text.return_value=[0.1]*384
    return embedder
@pytest.fixture
def mock_vector_store():
    store=MagicMock()
    store.dimensions=384
    store.embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    store.search.return_value=[
        RetrievedDocument(
            chunk_id="chunk-1",
            page_content="FastAPI is a Python web framework.",
            score=0.85,
            metadata={"source":"https://fastapi.tiangolo.com/"}
        )
    ]
    return store
@pytest.fixture
def retriever(mock_embedder,mock_vector_store,monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY","dummy-test-key")
    monkeypatch.setenv("RETRIEVAL_TOP_K","5")
    get_settings.cache_clear()
    try:
        yield SemanticRetriever(mock_embedder,mock_vector_store)
    finally:
        get_settings.cache_clear()
def test_successful_retrieval(retriever):
    results=retriever.retrieve("What is FastAPI?")
    assert len(results)==1
    assert isinstance(results[0],RetrievedDocument)
    assert results[0].chunk_id=="chunk-1"
def test_query_embedding(retriever,mock_embedder):
    retriever.retrieve("What is FastAPI?")
    mock_embedder.embed_text.assert_called_once_with("What is FastAPI?")
def test_default_top_k(retriever,mock_vector_store):
    retriever.retrieve("FastAPI")
    assert mock_vector_store.search.call_args.kwargs["top_k"]==5
def test_custom_top_k(retriever,mock_vector_store):
    retriever.retrieve("FastAPI",top_k=3)
    assert mock_vector_store.search.call_args.kwargs["top_k"]==3
def test_query_vector_mapping(retriever,mock_vector_store):
    retriever.retrieve("FastAPI")
    assert mock_vector_store.search.call_args.kwargs["query_vector"]==[0.1]*384
def test_score_threshold_forwarding(retriever,mock_vector_store):
    retriever.retrieve("FastAPI",score_threshold=0.3)
    assert mock_vector_store.search.call_args.kwargs["score_threshold"]==0.3
def test_source_filter_forwarding(retriever,mock_vector_store):
    source="https://fastapi.tiangolo.com/"
    retriever.retrieve("FastAPI",source=source)
    assert mock_vector_store.search.call_args.kwargs["source"]==source
def test_empty_query(retriever,mock_embedder):
    with pytest.raises(ValueError,match="empty"):
        retriever.retrieve("")
    mock_embedder.embed_text.assert_not_called()
def test_whitespace_query(retriever):
    with pytest.raises(ValueError,match="empty"):
        retriever.retrieve("   ")
def test_invalid_query_type(retriever):
    with pytest.raises(ValueError,match="string"):
        retriever.retrieve(None)
def test_zero_top_k(retriever):
    with pytest.raises(ValueError,match="top_k"):
        retriever.retrieve("FastAPI",top_k=0)
def test_negative_top_k(retriever):
    with pytest.raises(ValueError,match="top_k"):
        retriever.retrieve("FastAPI",top_k=-5)
def test_query_whitespace_removal(retriever,mock_embedder):
    retriever.retrieve("   FastAPI   ")
    mock_embedder.embed_text.assert_called_once_with("FastAPI")
def test_no_results(retriever,mock_vector_store):
    mock_vector_store.search.return_value=[]
    assert retriever.retrieve("Unrelated question")==[]
def test_embedding_failure(retriever,mock_embedder,mock_vector_store):
    mock_embedder.embed_text.side_effect=EmbeddingError("Embedding failed")
    with pytest.raises(RetrievalError):
        retriever.retrieve("FastAPI")
    mock_vector_store.search.assert_not_called()
def test_vector_search_failure(retriever,mock_vector_store):
    mock_vector_store.search.side_effect=VectorStoreError("Search failed")
    with pytest.raises(RetrievalError):
        retriever.retrieve("FastAPI")
def test_value_error_propagation(retriever,mock_embedder):
    mock_embedder.embed_text.side_effect=ValueError("Token limit exceeded")
    with pytest.raises(ValueError,match="Token limit exceeded"):
        retriever.retrieve("Long query")
def test_dimension_mismatch(retriever,mock_embedder,mock_vector_store):
    mock_embedder.dimensions=768
    with pytest.raises(RetrievalError,match="dimension mismatch"):
        SemanticRetriever(mock_embedder,mock_vector_store)
def test_model_mismatch(retriever,mock_embedder,mock_vector_store):
    mock_embedder.model_name="different-model"
    with pytest.raises(RetrievalError,match="model mismatch"):
        SemanticRetriever(mock_embedder,mock_vector_store)
def test_collection_validation(retriever,mock_vector_store):
    mock_vector_store.validate_collection.assert_called_once()
def test_metadata_preservation(retriever):
    results=retriever.retrieve("FastAPI")
    assert results[0].metadata["source"]=="https://fastapi.tiangolo.com/"
def test_similarity_score_preservation(retriever):
    results=retriever.retrieve("FastAPI")
    assert results[0].score==0.85
