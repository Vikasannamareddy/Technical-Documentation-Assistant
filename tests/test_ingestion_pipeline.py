import pytest
from unittest.mock import MagicMock
from app.ingestion.document import Document
from app.ingestion.sources import DocumentationSource
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.web_loader import WebLoaderError
from app.embeddings.embedder import EmbeddingError
from app.vector_store.qdrant_store import VectorStoreError
@pytest.fixture
def source():
    return DocumentationSource("https://docs.python.org/3.11/tutorial/classes.html","python","classes","3.11")
@pytest.fixture
def pipeline():
    loader=MagicMock()
    chunker=MagicMock()
    document_embedder=MagicMock()
    vector_store=MagicMock()
    loader.load_source.return_value=Document(page_content="Python classes support inheritance.")
    chunker.chunk_document.return_value=[
        Document(page_content="Python classes",metadata={"chunk_id":"chunk-1"}),
        Document(page_content="Support inheritance",metadata={"chunk_id":"chunk-2"})
    ]
    document_embedder.embed_documents.return_value=[MagicMock(),MagicMock()]
    vector_store.upsert_documents.return_value=2
    vector_store.collection_name="test_collection"
    vector_store.count_points.side_effect=[0,2]
    return IngestionPipeline(loader,chunker,document_embedder,vector_store)
def test_successful_source_ingestion(pipeline,source):
    result=pipeline.ingest_source(source)
    assert result.status=="success"
    assert result.chunks==2
    assert result.embeddings==2
    assert result.upserted_points==2
def test_source_metadata(pipeline,source):
    result=pipeline.ingest_source(source)
    assert result.source==source.url
    assert result.framework==source.framework
    assert result.topic==source.topic
def test_loader_called(pipeline,source):
    pipeline.ingest_source(source)
    pipeline.loader.load_source.assert_called_once_with(source)
def test_chunker_called(pipeline,source):
    pipeline.ingest_source(source)
    pipeline.chunker.chunk_document.assert_called_once_with(pipeline.loader.load_source.return_value)
def test_embedder_called(pipeline,source):
    pipeline.ingest_source(source)
    pipeline.document_embedder.embed_documents.assert_called_once_with(pipeline.chunker.chunk_document.return_value)
def test_vector_store_called(pipeline,source):
    pipeline.ingest_source(source)
    pipeline.vector_store.upsert_documents.assert_called_once_with(pipeline.document_embedder.embed_documents.return_value)
def test_fetch_failure(pipeline,source):
    pipeline.loader.load_source.side_effect=WebLoaderError("Fetch failed")
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert result.error.startswith("fetch:")
    pipeline.chunker.chunk_document.assert_not_called()
def test_chunking_failure(pipeline,source):
    pipeline.chunker.chunk_document.side_effect=ValueError("Chunking failed")
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert result.error.startswith("chunking:")
    pipeline.document_embedder.embed_documents.assert_not_called()
def test_empty_chunks(pipeline,source):
    pipeline.chunker.chunk_document.return_value=[]
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert "No chunks generated" in result.error
    pipeline.document_embedder.embed_documents.assert_not_called()
def test_embedding_failure(pipeline,source):
    pipeline.document_embedder.embed_documents.side_effect=EmbeddingError("Embedding failed")
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert result.error.startswith("embedding:")
    pipeline.vector_store.upsert_documents.assert_not_called()
def test_embedding_count_mismatch(pipeline,source):
    pipeline.document_embedder.embed_documents.return_value=[MagicMock()]
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert "Embedding count does not match" in result.error
    pipeline.vector_store.upsert_documents.assert_not_called()
def test_upsert_failure(pipeline,source):
    pipeline.vector_store.upsert_documents.side_effect=VectorStoreError("Upsert failed")
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert result.error.startswith("upsert:")
def test_upsert_count_mismatch(pipeline,source):
    pipeline.vector_store.upsert_documents.return_value=1
    result=pipeline.ingest_source(source)
    assert result.status=="failed"
    assert "Upserted point count does not match" in result.error
def test_latency_recording(pipeline,source):
    result=pipeline.ingest_source(source)
    assert result.total_latency>=0
    assert result.fetch_latency>=0
    assert result.chunking_latency>=0
    assert result.embedding_latency>=0
    assert result.upsert_latency>=0
def test_successful_pipeline_run(pipeline,source):
    report=pipeline.run([source])
    assert report.total_sources==1
    assert report.successful_sources==1
    assert report.failed_sources==0
    assert report.total_chunks==2
    assert report.total_embeddings==2
    assert report.total_upserted_points==2
def test_collection_counts(pipeline,source):
    report=pipeline.run([source])
    assert report.points_before==0
    assert report.points_after==2
def test_collection_initialization(pipeline,source):
    pipeline.run([source])
    pipeline.vector_store.ensure_collection.assert_called_once()
def test_empty_source_list(pipeline):
    with pytest.raises(ValueError,match="No documentation sources"):
        pipeline.run([])
def test_duplicate_sources(pipeline,source):
    with pytest.raises(ValueError,match="Duplicate"):
        pipeline.run([source,source])
def test_collection_failure(pipeline,source):
    pipeline.vector_store.ensure_collection.side_effect=VectorStoreError("Unavailable")
    with pytest.raises(VectorStoreError):
        pipeline.run([source])
    pipeline.loader.load_source.assert_not_called()
def test_failure_isolation(pipeline,source):
    second_source=DocumentationSource("https://fastapi.tiangolo.com/tutorial/","fastapi","tutorial","latest")
    pipeline.loader.load_source.side_effect=[
        WebLoaderError("First source failed"),
        Document(page_content="FastAPI documentation")
    ]
    report=pipeline.run([source,second_source])
    assert report.total_sources==2
    assert report.successful_sources==1
    assert report.failed_sources==1
    assert report.results[0].status=="failed"
    assert report.results[1].status=="success"
def test_report_timestamps(pipeline,source):
    report=pipeline.run([source])
    assert report.started_at
    assert report.completed_at
    assert report.total_latency>=0
def test_report_character_count(pipeline,source):
    report=pipeline.run([source])
    assert report.total_characters==len(pipeline.loader.load_source.return_value.page_content)
