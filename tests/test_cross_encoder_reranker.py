from copy import deepcopy
from dataclasses import FrozenInstanceError
from unittest.mock import Mock
import numpy as np
import pytest
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.retrieved_document import RetrievedDocument
from app.retrieval.reranking_exceptions import (
    RerankerInferenceError,
    InvalidRerankingScoresError
)
from unittest.mock import patch
from types import SimpleNamespace
from app.retrieval.reranking_exceptions import RerankerInitializationError
@pytest.fixture
def mock_model():
    model=Mock()
    model.device="cpu"
    model.max_length=512
    model.predict.return_value=np.array([
        0.5,
        8.2,
        3.1
    ])
    model.tokenizer.side_effect=lambda queries,texts,**kwargs:{
        "input_ids":[
            list(range(20))
            for _ in texts
        ]
    }
    return model
@pytest.fixture
def reranker(mock_model):
    return CrossEncoderReranker(
        model=mock_model,
        batch_size=4,
        max_length=512,
        default_top_k=2
    )
@pytest.fixture
def documents():
    return [
        RetrievedDocument(
            chunk_id="A",
            page_content="Python lists",
            score=0.03,
            metadata={
                "source":"source_a",
                "retrieval_method":"rrf",
                "retrieval_ranks":{"semantic":1}
            }
        ),
        RetrievedDocument(
            chunk_id="B",
            page_content="Python exception handling",
            score=0.02,
            metadata={
                "source":"source_b",
                "retrieval_method":"rrf",
                "retrieval_ranks":{"semantic":2}
            }
        ),
        RetrievedDocument(
            chunk_id="C",
            page_content="Python finally clause",
            score=0.01,
            metadata={
                "source":"source_c",
                "retrieval_method":"rrf",
                "retrieval_ranks":{"semantic":3}
            }
        )
    ]
def test_ranking_order(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents,
        top_k=3
    )
    assert [
        document.chunk_id
        for document in result
    ]==["B","C","A"]
def test_default_top_k(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents
    )
    assert len(result)==2
def test_top_k_larger_than_candidates(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents,
        top_k=10
    )
    assert len(result)==3
def test_original_documents_unchanged(reranker,documents):
    snapshot=deepcopy(documents)
    reranker.rerank(
        "Python exceptions",
        documents
    )
    assert documents==snapshot
def test_nested_metadata_is_copied(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents
    )
    result[0].metadata["retrieval_ranks"]["semantic"]=99
    assert documents[1].metadata["retrieval_ranks"]["semantic"]==2
def test_original_score_preserved(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents
    )
    assert result[0].metadata["pre_rerank_score"]==0.02
    assert result[0].score==pytest.approx(8.2)
def test_ranking_metadata(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents
    )
    metadata=result[0].metadata
    assert metadata["pre_rerank_rank"]==2
    assert metadata["reranking_rank"]==1
    assert metadata["pre_rerank_method"]=="rrf"
    assert metadata["retrieval_method"]=="cross_encoder"
    assert metadata["reranking_score_type"]=="raw_logit"
def test_source_preserved(reranker,documents):
    result=reranker.rerank(
        "Python exceptions",
        documents
    )
    assert result[0].metadata["source"]=="source_b"
def test_query_document_pairs(reranker,documents,mock_model):
    reranker.rerank(
        " Python exceptions ",
        documents
    )
    args,kwargs=mock_model.predict.call_args
    assert args[0]==[
        ("Python exceptions","Python lists"),
        ("Python exceptions","Python exception handling"),
        ("Python exceptions","Python finally clause")
    ]
    assert kwargs["batch_size"]==4
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is False
def test_tie_preserves_original_order(reranker,documents,mock_model):
    mock_model.predict.return_value=np.array([
        5.0,
        5.0,
        5.0
    ])
    result=reranker.rerank(
        "Python exceptions",
        documents,
        top_k=3
    )
    assert [
        document.chunk_id
        for document in result
    ]==["A","B","C"]
def test_negative_scores_are_ranked(reranker,documents,mock_model):
    mock_model.predict.return_value=np.array([
        -8.0,
        -2.0,
        -5.0
    ])
    result=reranker.rerank(
        "Python exceptions",
        documents,
        top_k=3
    )
    assert [
        document.chunk_id
        for document in result
    ]==["B","C","A"]
def test_empty_documents(reranker,mock_model):
    result=reranker.rerank_with_diagnostics(
        "Python exceptions",
        []
    )
    assert result.documents==[]
    assert result.diagnostics.candidate_count==0
    assert result.diagnostics.final_count==0
    assert result.diagnostics.min_score is None
    assert result.diagnostics.max_score is None
    assert result.diagnostics.mean_score is None
    mock_model.predict.assert_not_called()
    mock_model.tokenizer.assert_not_called()
@pytest.mark.parametrize("query",[""," ","\n","\t"])
def test_empty_query(reranker,documents,query):
    with pytest.raises(ValueError):
        reranker.rerank(query,documents)
@pytest.mark.parametrize("query",[None,123,[],{}])
def test_invalid_query_type(reranker,documents,query):
    with pytest.raises(TypeError):
        reranker.rerank(query,documents)
@pytest.mark.parametrize("top_k",[0,-1,True,2.5,"3"])
def test_invalid_top_k(reranker,documents,top_k):
    with pytest.raises(ValueError):
        reranker.rerank(
            "Python exceptions",
            documents,
            top_k=top_k
        )
def test_duplicate_documents(reranker,documents):
    with pytest.raises(ValueError,match="Duplicate chunk_id"):
        reranker.rerank(
            "Python exceptions",
            documents+[documents[0]]
        )
def test_invalid_document_list(reranker,documents):
    with pytest.raises(TypeError):
        reranker.rerank(
            "Python exceptions",
            tuple(documents)
        )
def test_invalid_document_type(reranker):
    with pytest.raises(TypeError):
        reranker.rerank(
            "Python exceptions",
            ["invalid document"]
        )
def test_empty_document_content(reranker,documents):
    documents[0].page_content=" "
    with pytest.raises(ValueError,match="Empty document content"):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_empty_chunk_id(reranker,documents):
    documents[0].chunk_id=""
    with pytest.raises(ValueError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_invalid_document_metadata(reranker,documents):
    documents[0].metadata=None
    with pytest.raises(TypeError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
@pytest.mark.parametrize("score",[float("nan"),float("inf"),float("-inf")])
def test_invalid_retrieval_score(reranker,documents,score):
    documents[0].score=score
    with pytest.raises(ValueError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
@pytest.mark.parametrize("predictions",[
    np.array([1.0,2.0]),
    np.array([1.0,2.0,3.0,4.0]),
    np.array([1.0,float("nan"),3.0]),
    np.array([1.0,float("inf"),3.0]),
    np.array([1.0,float("-inf"),3.0]),
    np.array([[1.0,2.0],[3.0,4.0],[5.0,6.0]]),
    np.array(["1","2","3"]),
    np.array([True,False,True]),
    np.array(1.0)
])
def test_invalid_predictions(
    reranker,
    documents,
    mock_model,
    predictions
):
    mock_model.predict.return_value=predictions
    with pytest.raises(InvalidRerankingScoresError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_column_vector_predictions(reranker,documents,mock_model):
    mock_model.predict.return_value=np.array([
        [1.0],
        [5.0],
        [3.0]
    ])
    result=reranker.rerank(
        "Python exceptions",
        documents,
        top_k=3
    )
    assert [
        document.chunk_id
        for document in result
    ]==["B","C","A"]
def test_inference_failure(reranker,documents,mock_model):
    mock_model.predict.side_effect=RuntimeError(
        "Simulated inference failure"
    )
    with pytest.raises(RerankerInferenceError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_programming_error_not_hidden(reranker,documents,mock_model):
    mock_model.predict.side_effect=TypeError(
        "Unexpected programming error"
    )
    with pytest.raises(TypeError):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_truncation_diagnostics(reranker,documents,mock_model):
    mock_model.tokenizer.side_effect=None
    mock_model.tokenizer.return_value={
        "input_ids":[
            list(range(20)),
            list(range(600)),
            list(range(512))
        ]
    }
    result=reranker.rerank_with_diagnostics(
        "Python exceptions",
        documents,
        top_k=3
    )
    assert result.diagnostics.truncated_pair_count==1
    assert result.diagnostics.max_pair_tokens==600
    assert result.documents[0].metadata["reranking_truncated"] is True
    assert result.documents[1].metadata["reranking_truncated"] is False
def test_diagnostics(reranker,documents):
    result=reranker.rerank_with_diagnostics(
        "Python exceptions",
        documents
    )
    diagnostics=result.diagnostics
    assert diagnostics.candidate_count==3
    assert diagnostics.final_count==2
    assert diagnostics.requested_top_k==2
    assert diagnostics.max_score==pytest.approx(8.2)
    assert diagnostics.min_score==pytest.approx(0.5)
    assert diagnostics.mean_score==pytest.approx(
        (0.5+8.2+3.1)/3
    )
    assert diagnostics.inference_latency_ms>=0
    assert diagnostics.total_latency_ms>=diagnostics.inference_latency_ms
def test_frozen_diagnostics(reranker,documents):
    result=reranker.rerank_with_diagnostics(
        "Python exceptions",
        documents
    )
    with pytest.raises(FrozenInstanceError):
        result.diagnostics.batch_size=16
@pytest.mark.parametrize("batch_size",[0,-1,True,1.5])
def test_invalid_batch_size(mock_model,batch_size):
    with pytest.raises(ValueError):
        CrossEncoderReranker(
            model=mock_model,
            batch_size=batch_size
        )
@pytest.mark.parametrize("max_length",[0,-1,True,4])
def test_invalid_max_length(mock_model,max_length):
    with pytest.raises(ValueError):
        CrossEncoderReranker(
            model=mock_model,
            max_length=max_length
        )
def test_model_length_mismatch(mock_model):
    with pytest.raises(ValueError,match="maximum length"):
        CrossEncoderReranker(
            model=mock_model,
            max_length=256
        )
def test_missing_predict_method():
    with pytest.raises(TypeError):
        CrossEncoderReranker(model=object())
def test_model_reuse(reranker,documents,mock_model):
    reranker.rerank(
        "First query",
        documents
    )
    reranker.rerank(
        "Second query",
        documents
    )
    assert mock_model.predict.call_count==2
    assert reranker.model is mock_model

def test_model_initialization_failure():
    with patch(
        "app.retrieval.cross_encoder_reranker.CrossEncoder",
        side_effect=OSError("Model unavailable")
    ):
        with pytest.raises(RerankerInitializationError) as error:
            CrossEncoderReranker()
        assert isinstance(error.value.__cause__,OSError)
def test_successful_model_initialization(mock_model):
    with patch(
        "app.retrieval.cross_encoder_reranker.CrossEncoder",
        return_value=mock_model
    ) as constructor:
        reranker=CrossEncoderReranker(
            device="cpu",
            max_length=512
        )
        assert reranker.model is mock_model
        constructor.assert_called_once_with(
            model_name_or_path=reranker.model_name,
            device="cpu",
            max_length=512
        )
def test_missing_tokenizer(mock_model):
    mock_model.tokenizer=None
    with pytest.raises(TypeError,match="tokenizer"):
        CrossEncoderReranker(model=mock_model)
def test_model_position_limit(mock_model):
    mock_model.model=SimpleNamespace(
        config=SimpleNamespace(
            max_position_embeddings=256
        )
    )
    with pytest.raises(ValueError,match="position limit"):
        CrossEncoderReranker(
            model=mock_model,
            max_length=512
        )
def test_tokenizer_failure(
    reranker,
    documents,
    mock_model
):
    mock_model.tokenizer.side_effect=RuntimeError(
        "Tokenizer failure"
    )
    with pytest.raises(
        RerankerInferenceError,
        match="token lengths"
    ):
        reranker.rerank(
            "Python exceptions",
            documents
        )
    mock_model.predict.assert_not_called()
def test_tokenizer_count_mismatch(
    reranker,
    documents,
    mock_model
):
    mock_model.tokenizer.side_effect=None
    mock_model.tokenizer.return_value={
        "input_ids":[[1,2,3]]
    }
    with pytest.raises(
        RerankerInferenceError,
        match="count mismatch"
    ):
        reranker.rerank(
            "Python exceptions",
            documents
        )
    mock_model.predict.assert_not_called()
@pytest.mark.parametrize("model_name",[""," ",123])
def test_invalid_model_name(mock_model,model_name):
    with pytest.raises(ValueError,match="model_name"):
        CrossEncoderReranker(
            model=mock_model,
            model_name=model_name
        )
@pytest.mark.parametrize("device",[""," ",123])
def test_invalid_device(mock_model,device):
    with pytest.raises(ValueError,match="device"):
        CrossEncoderReranker(
            model=mock_model,
            device=device
        )
@pytest.mark.parametrize("score",[True,"invalid",None])
def test_invalid_document_score_type(
    reranker,
    documents,
    score
):
    documents[0].score=score
    with pytest.raises(TypeError,match="numeric"):
        reranker.rerank(
            "Python exceptions",
            documents
        )
def test_invalid_ragged_predictions(
    reranker,
    documents,
    mock_model
):
    mock_model.predict.return_value=[
        [1.0],
        [2.0,3.0],
        [4.0]
    ]
    with pytest.raises(InvalidRerankingScoresError):
        reranker.rerank(
            "Python exceptions",
            documents
        )

