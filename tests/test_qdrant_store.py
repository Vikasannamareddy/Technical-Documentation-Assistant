
import pytest
from uuid import uuid4
from unittest.mock import MagicMock
from qdrant_client import QdrantClient,models
from app.core.config import get_settings
from app.embeddings.embedded_document import EmbeddedDocument
from app.vector_store.qdrant_store import QdrantVectorStore,VectorStoreError
from app.retrieval.retrieved_document import RetrievedDocument
# ==================== FIXTURES ====================
@pytest.fixture
def mock_client():
    client=MagicMock()
    point=MagicMock()
    point.id="chunk-1"
    point.score=0.85
    point.payload={
        "page_content":"FastAPI is a Python web framework.",
        "source":"https://fastapi.tiangolo.com/",
        "title":"FastAPI",
        "chunk_index":0
    }
    client.query_points.return_value.points=[point]
    return client
@pytest.fixture
def vector_store(mock_client):
    store=QdrantVectorStore.__new__(QdrantVectorStore)
    store.client=mock_client
    store.collection_name="technical_documentation"
    store.dimensions=384
    store.embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    return store
@pytest.fixture
def query_vector():
    return [0.1]*384
@pytest.fixture
def test_settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY","dummy-test-key")
    monkeypatch.setenv("QDRANT_MODE","local")
    monkeypatch.setenv("QDRANT_COLLECTION_NAME","test_collection")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS","384")
    monkeypatch.setenv("EMBEDDING_MODEL","sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("QDRANT_BATCH_SIZE","2")
    get_settings.cache_clear()
    try:
        yield get_settings()
    finally:
        get_settings.cache_clear()
@pytest.fixture
def memory_store(test_settings):
    client=QdrantClient(":memory:")
    store=QdrantVectorStore(client=client)
    try:
        yield store
    finally:
        store.close()
@pytest.fixture
def sample_document(test_settings):
    return EmbeddedDocument(
        chunk_id=str(uuid4()),
        page_content="FastAPI is a Python web framework.",
        embedding=[0.1]*384,
        metadata={
            "source":"https://fastapi.tiangolo.com/",
            "embedding_model":test_settings.EMBEDDING_MODEL,
            "embedding_dimensions":384
        }
    )
# ==================== SEMANTIC SEARCH TESTS (30) ====================
def test_successful_search(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert len(results)==1
    assert isinstance(results[0],RetrievedDocument)
def test_chunk_id_mapping(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert results[0].chunk_id=="chunk-1"
def test_page_content_mapping(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert results[0].page_content=="FastAPI is a Python web framework."
def test_score_mapping(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert results[0].score==0.85
def test_metadata_mapping(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert results[0].metadata["source"]=="https://fastapi.tiangolo.com/"
    assert results[0].metadata["title"]=="FastAPI"
    assert results[0].metadata["chunk_index"]==0
def test_content_removed_from_metadata(vector_store,query_vector):
    results=vector_store.search(query_vector)
    assert "page_content" not in results[0].metadata
def test_default_top_k(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["limit"]==5
def test_custom_top_k(vector_store,mock_client,query_vector):
    vector_store.search(query_vector,top_k=3)
    assert mock_client.query_points.call_args.kwargs["limit"]==3
def test_collection_name(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["collection_name"]=="technical_documentation"
def test_query_vector_forwarding(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["query"]==query_vector
def test_payload_enabled(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["with_payload"] is True
def test_vectors_disabled(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["with_vectors"] is False
def test_score_threshold(vector_store,mock_client,query_vector):
    vector_store.search(query_vector,score_threshold=0.3)
    assert mock_client.query_points.call_args.kwargs["score_threshold"]==0.3
def test_source_filter(vector_store,mock_client,query_vector):
    source="https://fastapi.tiangolo.com/"
    vector_store.search(query_vector,source=source)
    query_filter=mock_client.query_points.call_args.kwargs["query_filter"]
    assert isinstance(query_filter,models.Filter)
    condition=query_filter.must[0]
    assert condition.key=="source"
    assert condition.match.value==source
def test_no_source_filter(vector_store,mock_client,query_vector):
    vector_store.search(query_vector)
    assert mock_client.query_points.call_args.kwargs["query_filter"] is None
def test_invalid_top_k(vector_store,query_vector):
    with pytest.raises(ValueError,match="top_k"):
        vector_store.search(query_vector,top_k=0)
def test_invalid_dimensions(vector_store):
    with pytest.raises(ValueError,match="dimensions"):
        vector_store.search([0.1]*128)
def test_nan_vector(vector_store):
    with pytest.raises(ValueError,match="invalid values"):
        vector_store.search([float("nan")]*384)
def test_infinite_vector(vector_store):
    with pytest.raises(ValueError,match="invalid values"):
        vector_store.search([float("inf")]*384)
def test_zero_vector(vector_store):
    with pytest.raises(ValueError,match="zero vector"):
        vector_store.search([0.0]*384)
def test_threshold_above_limit(vector_store,query_vector):
    with pytest.raises(ValueError,match="Score threshold"):
        vector_store.search(query_vector,score_threshold=1.5)
def test_threshold_below_limit(vector_store,query_vector):
    with pytest.raises(ValueError,match="Score threshold"):
        vector_store.search(query_vector,score_threshold=-1.5)
def test_empty_source(vector_store,query_vector):
    with pytest.raises(ValueError,match="Source filter"):
        vector_store.search(query_vector,source="   ")
def test_no_results(vector_store,mock_client,query_vector):
    mock_client.query_points.return_value.points=[]
    assert vector_store.search(query_vector)==[]
def test_missing_content(vector_store,mock_client,query_vector):
    point=mock_client.query_points.return_value.points[0]
    point.payload={"source":"https://fastapi.tiangolo.com/"}
    assert vector_store.search(query_vector)==[]
def test_empty_content(vector_store,mock_client,query_vector):
    point=mock_client.query_points.return_value.points[0]
    point.payload["page_content"]="   "
    assert vector_store.search(query_vector)==[]
def test_invalid_content_type(vector_store,mock_client,query_vector):
    point=mock_client.query_points.return_value.points[0]
    point.payload["page_content"]=123
    assert vector_store.search(query_vector)==[]
def test_missing_payload(vector_store,mock_client,query_vector):
    point=mock_client.query_points.return_value.points[0]
    point.payload=None
    assert vector_store.search(query_vector)==[]
def test_search_failure(vector_store,mock_client,query_vector):
    mock_client.query_points.side_effect=RuntimeError("Database unavailable")
    with pytest.raises(VectorStoreError,match="Failed to retrieve"):
        vector_store.search(query_vector)
def test_original_payload_unchanged(vector_store,mock_client,query_vector):
    point=mock_client.query_points.return_value.points[0]
    original_payload=point.payload.copy()
    vector_store.search(query_vector)
    assert point.payload==original_payload
# ==================== INITIALIZATION AND HEALTH TESTS (6) ====================
def test_store_initialization(memory_store):
    assert memory_store.dimensions==384
    assert memory_store.collection_name=="test_collection"
    assert memory_store.batch_size==2
    assert memory_store.mode=="local"
def test_health_check_success(memory_store):
    assert memory_store.health_check() is True
def test_health_check_failure(vector_store,mock_client):
    mock_client.get_collections.side_effect=RuntimeError("Connection failed")
    assert vector_store.health_check() is False
def test_initialization_failure(test_settings):
    client=MagicMock()
    client.get_collections.side_effect=RuntimeError("Connection failed")
    with pytest.raises(VectorStoreError,match="Failed to initialize"):
        QdrantVectorStore(client=client)
def test_local_initialization(test_settings,monkeypatch,tmp_path):
    monkeypatch.setenv("QDRANT_PATH",str(tmp_path/"qdrant"))
    get_settings.cache_clear()
    store=QdrantVectorStore()
    try:
        assert store.health_check() is True
        assert (tmp_path/"qdrant").exists()
    finally:
        store.close()
def test_close_connection(vector_store,mock_client):
    vector_store.close()
    mock_client.close.assert_called_once()
# ==================== COLLECTION MANAGEMENT TESTS (10) ====================
def test_collection_creation(memory_store):
    memory_store.ensure_collection()
    assert memory_store.client.collection_exists(memory_store.collection_name)
def test_repeated_collection_creation(memory_store):
    memory_store.ensure_collection()
    memory_store.ensure_collection()
    assert memory_store.client.collection_exists(memory_store.collection_name)
def test_collection_dimensions(memory_store):
    memory_store.ensure_collection()
    collection=memory_store.client.get_collection(memory_store.collection_name)
    assert collection.config.params.vectors.size==384
def test_collection_distance(memory_store):
    memory_store.ensure_collection()
    collection=memory_store.client.get_collection(memory_store.collection_name)
    assert collection.config.params.vectors.distance==models.Distance.COSINE
def test_collection_dimension_mismatch(memory_store):
    memory_store.client.create_collection(
        collection_name=memory_store.collection_name,
        vectors_config=models.VectorParams(size=128,distance=models.Distance.COSINE)
    )
    with pytest.raises(VectorStoreError,match="dimension mismatch"):
        memory_store.ensure_collection()
def test_collection_distance_mismatch(memory_store):
    memory_store.client.create_collection(
        collection_name=memory_store.collection_name,
        vectors_config=models.VectorParams(size=384,distance=models.Distance.EUCLID)
    )
    with pytest.raises(VectorStoreError,match="distance mismatch"):
        memory_store.ensure_collection()
def test_unsupported_vector_configuration(memory_store):
    memory_store.client.create_collection(
        collection_name=memory_store.collection_name,
        vectors_config={"dense":models.VectorParams(size=384,distance=models.Distance.COSINE)}
    )
    with pytest.raises(VectorStoreError,match="Unsupported"):
        memory_store.validate_collection()
def test_collection_creation_failure(vector_store,mock_client):
    mock_client.collection_exists.side_effect=RuntimeError("Database failure")
    with pytest.raises(VectorStoreError,match="Failed to initialize collection"):
        vector_store.ensure_collection()
def test_collection_validation_failure(vector_store,mock_client):
    mock_client.get_collection.side_effect=RuntimeError("Database failure")
    with pytest.raises(VectorStoreError,match="Failed to validate collection"):
        vector_store.validate_collection()
def test_incompatible_embedding_model(memory_store):
    memory_store.ensure_collection()
    memory_store.client.upsert(
        collection_name=memory_store.collection_name,
        points=[models.PointStruct(id=str(uuid4()),vector=[0.1]*384,payload={"embedding_model":"different-model"})],
        wait=True
    )
    with pytest.raises(VectorStoreError,match="incompatible"):
        memory_store.validate_collection()
# ==================== POINT VALIDATION TESTS (10) ====================
def test_build_point(memory_store,sample_document):
    point=memory_store._build_point(sample_document)
    assert isinstance(point,models.PointStruct)
    assert point.id==sample_document.chunk_id
    assert len(point.vector)==384
def test_point_payload_mapping(memory_store,sample_document):
    point=memory_store._build_point(sample_document)
    assert point.payload["page_content"]==sample_document.page_content
    assert point.payload["source"]==sample_document.metadata["source"]
    assert point.payload["chunk_id"]==sample_document.chunk_id
def test_invalid_chunk_uuid(memory_store,sample_document):
    sample_document.chunk_id="invalid-uuid"
    with pytest.raises(ValueError,match="Invalid chunk UUID"):
        memory_store._build_point(sample_document)
def test_empty_document_content(memory_store,sample_document):
    sample_document.page_content="   "
    with pytest.raises(ValueError,match="content cannot be empty"):
        memory_store._build_point(sample_document)
def test_invalid_document_dimensions(memory_store,sample_document):
    sample_document.embedding=[0.1]*128
    with pytest.raises(ValueError,match="Invalid embedding dimensions"):
        memory_store._build_point(sample_document)
def test_document_nan_embedding(memory_store,sample_document):
    sample_document.embedding=[float("nan")]*384
    with pytest.raises(ValueError,match="invalid values"):
        memory_store._build_point(sample_document)
def test_document_infinite_embedding(memory_store,sample_document):
    sample_document.embedding=[float("inf")]*384
    with pytest.raises(ValueError,match="invalid values"):
        memory_store._build_point(sample_document)
def test_document_zero_embedding(memory_store,sample_document):
    sample_document.embedding=[0.0]*384
    with pytest.raises(ValueError,match="Zero vectors"):
        memory_store._build_point(sample_document)
def test_document_model_mismatch(memory_store,sample_document):
    sample_document.metadata["embedding_model"]="different-model"
    with pytest.raises(ValueError,match="model mismatch"):
        memory_store._build_point(sample_document)
def test_original_document_metadata_unchanged(memory_store,sample_document):
    original_metadata=sample_document.metadata.copy()
    memory_store._build_point(sample_document)
    assert sample_document.metadata==original_metadata
# ==================== UPSERT AND COUNT TESTS (10) ====================
def test_successful_upsert(memory_store,sample_document):
    result=memory_store.upsert_documents([sample_document])
    assert result==1
    assert memory_store.count_points()==1
def test_empty_upsert(memory_store):
    assert memory_store.upsert_documents([])==0
def test_duplicate_upsert_prevention(memory_store,sample_document):
    memory_store.upsert_documents([sample_document])
    memory_store.upsert_documents([sample_document])
    assert memory_store.count_points()==1
def test_duplicate_input_ids(memory_store,sample_document):
    with pytest.raises(ValueError,match="Duplicate chunk IDs"):
        memory_store.upsert_documents([sample_document,sample_document])
def test_batch_upsert(memory_store,sample_document,monkeypatch):
    original_upsert=memory_store.client.upsert
    mock_upsert=MagicMock(wraps=original_upsert)
    monkeypatch.setattr(memory_store.client,"upsert",mock_upsert)
    documents=[
        EmbeddedDocument(
            chunk_id=str(uuid4()),
            page_content=f"Document number {i}",
            embedding=[0.1]*384,
            metadata=sample_document.metadata.copy()
        )
        for i in range(5)
    ]
    result=memory_store.upsert_documents(documents)
    assert result==5
    assert memory_store.count_points()==5
    assert mock_upsert.call_count==3
    batch_sizes=[len(call.kwargs["points"]) for call in mock_upsert.call_args_list]
    assert batch_sizes==[2,2,1]
def test_upsert_updates_existing_document(memory_store,sample_document):
    memory_store.upsert_documents([sample_document])
    sample_document.page_content="Updated FastAPI documentation."
    memory_store.upsert_documents([sample_document])
    points=memory_store.client.retrieve(
        collection_name=memory_store.collection_name,
        ids=[sample_document.chunk_id],
        with_payload=True
    )
    assert memory_store.count_points()==1
    assert points[0].payload["page_content"]=="Updated FastAPI documentation."
def test_empty_collection_count(memory_store):
    memory_store.ensure_collection()
    assert memory_store.count_points()==0
def test_count_failure(vector_store,mock_client):
    mock_client.count.side_effect=RuntimeError("Database failure")
    with pytest.raises(VectorStoreError,match="Failed to count"):
        vector_store.count_points()
def test_upsert_failure(memory_store,sample_document,monkeypatch):
    memory_store.ensure_collection()
    monkeypatch.setattr(memory_store.client,"upsert",MagicMock(side_effect=RuntimeError("Write failed")))
    with pytest.raises(VectorStoreError,match="Vector upsert failed"):
        memory_store.upsert_documents([sample_document])
def test_invalid_document_prevents_partial_write(memory_store,sample_document):
    memory_store.ensure_collection()
    invalid_document=EmbeddedDocument(
        chunk_id=str(uuid4()),
        page_content="Invalid document",
        embedding=[0.1]*128,
        metadata=sample_document.metadata.copy()
    )
    with pytest.raises(ValueError):
        memory_store.upsert_documents([sample_document,invalid_document])
    assert memory_store.count_points()==0
# ==================== REAL QDRANT INTEGRATION TESTS (4) ====================
def test_real_similarity_search(memory_store,sample_document):
    memory_store.upsert_documents([sample_document])
    results=memory_store.search(sample_document.embedding,top_k=1)
    assert len(results)==1
    assert results[0].chunk_id==sample_document.chunk_id
    assert results[0].score==pytest.approx(1.0,abs=1e-5)
def test_real_score_threshold(memory_store,sample_document):
    memory_store.upsert_documents([sample_document])
    opposite_vector=[-0.1]*384
    results=memory_store.search(opposite_vector,score_threshold=0.3)
    assert results==[]
def test_real_metadata_filter(memory_store,sample_document):
    memory_store.upsert_documents([sample_document])
    results=memory_store.search(sample_document.embedding,source="https://docs.python.org/")
    assert results==[]
def test_real_empty_collection_search(memory_store):
    memory_store.ensure_collection()
    results=memory_store.search([0.1]*384)
    assert results==[]
