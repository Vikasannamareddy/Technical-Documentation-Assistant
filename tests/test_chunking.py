import pytest
from app.ingestion.document import Document
from app.ingestion.chunker import DocumentChunker
@pytest.fixture
def sample_document():
    return Document(
        page_content=(
            "Python is a popular programming language. "
            "It supports object-oriented programming. "
            "Python is widely used in machine learning.\n\n"
            "FastAPI is a modern web framework. "
            "It is used to develop REST APIs.\n\n"
        ) * 20,
        metadata={
            "source": "https://example.com/docs",
            "title": "Sample Documentation"
        }
    )
@pytest.fixture
def chunker():
    return DocumentChunker(
        chunk_size=200,
        chunk_overlap=30
    )
def test_chunks_are_generated(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    assert len(chunks) > 0
def test_chunk_size_limit(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    assert all(
        len(chunk.page_content) <= 200
        for chunk in chunks
    )
def test_no_empty_chunks(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    assert all(
        chunk.page_content.strip()
        for chunk in chunks
    )
def test_metadata_preservation(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    for chunk in chunks:
        assert chunk.metadata["source"] == (
            sample_document.metadata["source"]
        )
        assert chunk.metadata["title"] == (
            sample_document.metadata["title"]
        )
def test_unique_chunk_ids(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]
    assert len(ids) == len(set(ids))
def test_deterministic_chunk_ids(chunker, sample_document):
    first_run = chunker.chunk_document(sample_document)
    second_run = chunker.chunk_document(sample_document)
    first_ids = [
        chunk.metadata["chunk_id"]
        for chunk in first_run
    ]
    second_ids = [
        chunk.metadata["chunk_id"]
        for chunk in second_run
    ]
    assert first_ids == second_ids
def test_empty_document(chunker):
    document = Document(
        page_content="",
        metadata={"source": "empty"}
    )
    assert chunker.chunk_document(document) == []
def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=0,
            chunk_overlap=0
        )
def test_negative_overlap():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=200,
            chunk_overlap=-10
        )
def test_invalid_overlap():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=100,
            chunk_overlap=150
        )
def test_chunk_metadata_accuracy(chunker, sample_document):
    chunks = chunker.chunk_document(sample_document)
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["total_chunks"] == len(chunks)
        assert chunk.metadata["chunk_size"] == len(
            chunk.page_content
        )
def test_multiple_documents(chunker, sample_document):
    second_document = Document(
        page_content="FastAPI supports REST APIs. " * 50,
        metadata={
            "source": "https://example.com/fastapi"
        }
    )
    chunks = chunker.chunk_documents(
        [sample_document, second_document]
    )
    sources = {
        chunk.metadata["source"]
        for chunk in chunks
    }
    assert sources == {
        "https://example.com/docs",
        "https://example.com/fastapi"
    }
def test_original_metadata_unchanged(chunker, sample_document):
    original_metadata = sample_document.metadata.copy()
    chunker.chunk_document(sample_document)
    assert sample_document.metadata == original_metadata