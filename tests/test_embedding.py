import numpy as np
import pytest
from unittest.mock import MagicMock
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder, EmbeddingError
# ==================== FIXTURES ====================

@pytest.fixture
def mock_model():
    model = MagicMock()

    # Support both SentenceTransformer dimension methods
    model.get_embedding_dimension.return_value = 384
    model.get_sentence_embedding_dimension.return_value = 384
    model.max_seq_length = 256
    model.tokenizer.return_value = {
        "input_ids": [101, 1000, 102]
    }

    # Generate a predefined normalized vector
    model.encode.return_value = np.full(
        (1, 384),
        1 / np.sqrt(384)
    )
    return model


@pytest.fixture
def embedder(mock_model, monkeypatch):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "dummy-test-key"
    )
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "384")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "8")
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    get_settings.cache_clear()
    try:
        yield LocalEmbedder(model=mock_model)
    finally:
        get_settings.cache_clear()

# ==================== TEST CASES ====================

# Test 1: Single text embedding
def test_single_embedding(embedder):
    result = embedder.embed_text(
        "Python is a programming language."
    )
    assert isinstance(result, list)
    assert len(result) == 384

# Test 2: Batch embedding generation
def test_batch_embeddings(embedder, mock_model):
    mock_model.encode.return_value = np.full(
        (3, 384),
        1 / np.sqrt(384)
    )
    texts = [
        "Python",
        "FastAPI",
        "Machine Learning"
    ]
    result = embedder.embed_texts(texts)
    assert len(result) == 3
    assert all(
        len(vector) == 384
        for vector in result
    )

# Test 3: Empty input list
def test_empty_input(embedder, mock_model):
    result = embedder.embed_texts([])
    assert result == []
    mock_model.encode.assert_not_called()

# Test 4: Empty string validation
def test_empty_string(embedder, mock_model):
    with pytest.raises(ValueError):
        embedder.embed_text("")
    mock_model.encode.assert_not_called()

# Test 5: Whitespace input validation
def test_whitespace_input(embedder, mock_model):
    with pytest.raises(ValueError):
        embedder.embed_text("   ")
    mock_model.encode.assert_not_called()

# Test 6: Invalid input type
def test_invalid_input_type(embedder, mock_model):
    with pytest.raises(ValueError):
        embedder.embed_texts([None])
    mock_model.encode.assert_not_called()

# Test 7: Invalid embedding dimensions
def test_invalid_embedding_dimensions(
    embedder,
    mock_model
):
    mock_model.encode.return_value = np.ones(
        (1, 128)
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_text("Python")

# Test 8: Embedding count mismatch
def test_embedding_count_mismatch(
    embedder,
    mock_model
):
    mock_model.encode.return_value = np.ones(
        (1, 384)
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_texts([
            "Python",
            "FastAPI"
        ])

# Test 9: NaN values in embeddings
def test_nan_embedding(embedder, mock_model):
    mock_model.encode.return_value = np.full(
        (1, 384),
        np.nan
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_text("Python")

# Test 10: Infinite values in embeddings
def test_infinite_embedding(
    embedder,
    mock_model
):
    mock_model.encode.return_value = np.full(
        (1, 384),
        np.inf
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_text("Python")

# Test 11: Model inference failure
def test_model_inference_failure(
    embedder,
    mock_model
):
    mock_model.encode.side_effect = RuntimeError(
        "Model inference failed"
    )
    with pytest.raises(EmbeddingError):
        embedder.embed_text("Python")

# Test 12: Oversized input validation
def test_oversized_text(
    embedder,
    mock_model
):
    mock_model.tokenizer.return_value = {
        "input_ids": list(range(300))
    }
    with pytest.raises(
        ValueError,
        match="exceeding"
    ):
        embedder.embed_text("Long document")
    mock_model.encode.assert_not_called()

# Test 13: Token counting
def test_token_count(embedder, mock_model):
    result = embedder.count_tokens(
        "Python",
        add_special_tokens=False
    )
    assert result == 3
    mock_model.tokenizer.assert_called_once_with(
        "Python",
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
        verbose=False
    )

# Test 14: Maximum sequence length
def test_max_sequence_length(embedder):
    assert embedder.get_max_sequence_length() == 256

# Test 15: Normalization parameter
def test_normalization_parameter(
    embedder,
    mock_model
):
    embedder.embed_text("Python")
    assert (
        mock_model.encode.call_args.kwargs[
            "normalize_embeddings"
        ] is True
    )

# Test 16: Batch size parameter
def test_batch_size_parameter(
    embedder,
    mock_model
):
    embedder.embed_text("Python")
    assert (
        mock_model.encode.call_args.kwargs[
            "batch_size"
        ] == embedder.batch_size
    )
    assert embedder.batch_size == 8

# Test 17: Exact model token limit
def test_exact_token_limit(
    embedder,
    mock_model
):
    mock_model.tokenizer.return_value = {
        "input_ids": list(range(256))
    }
    result = embedder.embed_text("Document")
    assert len(result) == 384
    mock_model.encode.assert_called_once()


# Test 18: Model dimension mismatch
def test_model_dimension_mismatch(
    mock_model,
    monkeypatch
):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "dummy-test-key"
    )
    monkeypatch.setenv(
        "EMBEDDING_DIMENSIONS",
        "384"
    )
    get_settings.cache_clear()
    mock_model.get_embedding_dimension.return_value = 128
    mock_model.get_sentence_embedding_dimension.return_value = 128
    try:
        with pytest.raises(EmbeddingError):
            LocalEmbedder(model=mock_model)
    finally:
        get_settings.cache_clear()
