import pytest
from unittest.mock import MagicMock
from app.ingestion.document import Document
from app.embeddings.embedder import EmbeddingError
from app.embeddings.document_embedder import DocumentEmbedder
from app.embeddings.embedded_document import EmbeddedDocument
# ==================== FIXTURES ====================

@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedder.dimensions = 384
    embedder.embed_texts.return_value = [
        [0.1] * 384,
        [0.2] * 384
    ]
    return embedder


@pytest.fixture
def document_embedder(mock_embedder):
    return DocumentEmbedder(mock_embedder)


@pytest.fixture
def sample_chunks():
    return [
        Document(
            page_content="Python is a programming language.",
            metadata={
                "chunk_id": "chunk-1",
                "source": "https://docs.python.org/",
                "chunk_index": 0
            }
        ),
        Document(
            page_content="FastAPI is a web framework.",
            metadata={
                "chunk_id": "chunk-2",
                "source": "https://fastapi.tiangolo.com/",
                "chunk_index": 0
            }
        )
    ]


# ==================== TEST CASES ====================
# Test 1: Successful document embedding
def test_embed_documents(document_embedder, sample_chunks):
    results = document_embedder.embed_documents(sample_chunks)
    assert len(results) == 2
    assert all(
        isinstance(doc, EmbeddedDocument)
        for doc in results
    )


# Test 2: Empty document list
def test_empty_documents(document_embedder, mock_embedder):
    results = document_embedder.embed_documents([])
    assert results == []
    mock_embedder.embed_texts.assert_not_called()

# Test 3: Metadata preservation
def test_metadata_preservation(document_embedder, sample_chunks):
    results = document_embedder.embed_documents(sample_chunks)
    for result, chunk in zip(results, sample_chunks, strict=True):
        assert result.metadata["source"] == chunk.metadata["source"]
        assert result.page_content == chunk.page_content
        assert result.metadata["chunk_index"] == chunk.metadata["chunk_index"]


# Test 4: Chunk ID mapping
def test_chunk_id_mapping(document_embedder, sample_chunks):
    results = document_embedder.embed_documents(sample_chunks)
    assert results[0].chunk_id == "chunk-1"
    assert results[1].chunk_id == "chunk-2"

# Test 5: Embedding mapping
def test_embedding_mapping(document_embedder, sample_chunks):
    results = document_embedder.embed_documents(sample_chunks)
    assert results[0].embedding == [0.1] * 384
    assert results[1].embedding == [0.2] * 384
    assert len(results[0].embedding) == 384
    assert len(results[1].embedding) == 384

# Test 6: Missing chunk ID
def test_missing_chunk_id(
    document_embedder,
    mock_embedder,
    sample_chunks
):
    sample_chunks[0].metadata.pop("chunk_id")
    with pytest.raises(ValueError):
        document_embedder.embed_documents(sample_chunks)
    mock_embedder.embed_texts.assert_not_called()

# Test 7: Duplicate chunk ID
def test_duplicate_chunk_id(
    document_embedder,
    mock_embedder,
    sample_chunks
):
    sample_chunks[1].metadata["chunk_id"] = "chunk-1"
    with pytest.raises(ValueError):
        document_embedder.embed_documents(sample_chunks)
    mock_embedder.embed_texts.assert_not_called()

# Test 8: Embedding count mismatch
def test_embedding_count_mismatch(
    document_embedder,
    mock_embedder,
    sample_chunks
):
    mock_embedder.embed_texts.return_value = [
        [0.1] * 384
    ]
    with pytest.raises(EmbeddingError):
        document_embedder.embed_documents(sample_chunks)

# Test 9: Embedding model metadata
def test_embedding_model_metadata(
    document_embedder,
    sample_chunks
):
    results = document_embedder.embed_documents(sample_chunks)
    for result in results:
        assert result.metadata["embedding_model"] == (
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        assert result.metadata["embedding_dimensions"] == 384

# Test 10: Original metadata remains unchanged
def test_original_metadata_unchanged(
    document_embedder,
    sample_chunks
):
    original_metadata = [
        chunk.metadata.copy()
        for chunk in sample_chunks
    ]
    document_embedder.embed_documents(sample_chunks)
    for chunk, original in zip(
        sample_chunks,
        original_metadata,
        strict=True
    ):
        assert chunk.metadata == original

# Test 11: Correct texts passed to embedding model
def test_texts_passed_to_embedder(
    document_embedder,
    mock_embedder,
    sample_chunks
):
    document_embedder.embed_documents(sample_chunks)

    mock_embedder.embed_texts.assert_called_once_with([
        "Python is a programming language.",
        "FastAPI is a web framework."
    ])

# Test 12: Embedding error propagation
def test_embedding_error_propagation(
    document_embedder,
    mock_embedder,
    sample_chunks
):
    mock_embedder.embed_texts.side_effect = EmbeddingError(
        "Embedding failed"
    )
    with pytest.raises(EmbeddingError, match="Embedding failed"):
        document_embedder.embed_documents(sample_chunks)
