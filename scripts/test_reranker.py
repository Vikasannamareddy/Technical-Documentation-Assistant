from copy import deepcopy
from dataclasses import asdict
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.retrieved_document import RetrievedDocument
def create_documents():
    contents=[
        "FastAPI automatically validates request bodies using Pydantic.",
        "Python lists support indexing and slicing.",
        "The finally clause executes whether an exception occurs or not.",
        "Python handles exceptions using try and except blocks.",
        "Exception handling allows programs to respond to runtime errors."
    ]
    return [
        RetrievedDocument(
            chunk_id=f"chunk_{index}",
            page_content=content,
            score=1/(60+index),
            metadata={
                "source":f"test_source_{index}",
                "retrieval_method":"rrf",
                "fusion_rank":index,
                "fusion_score":1/(60+index),
                "retrieval_ranks":{
                    "semantic":index
                }
            }
        )
        for index,content in enumerate(
            contents,
            start=1
        )
    ]
def print_original_documents(documents):
    print("\nORIGINAL HYBRID RANKING")
    print("="*80)
    for rank,document in enumerate(
        documents,
        start=1
    ):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Retrieval score: {document.score:.6f}")
        print(f"Content: {document.page_content}")
def print_reranked_documents(documents):
    print("\nCROSS-ENCODER RANKING")
    print("="*80)
    for document in documents:
        metadata=document.metadata
        print(f"\nNew rank: {metadata['reranking_rank']}")
        print(f"Original rank: {metadata['pre_rerank_rank']}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Original score: {metadata['pre_rerank_score']:.6f}")
        print(f"Reranking score: {document.score:.6f}")
        print(f"Pair tokens: {metadata['reranking_pair_tokens']}")
        print(f"Truncated: {metadata['reranking_truncated']}")
        print(f"Content: {document.page_content}")
def validate_results(
    original_documents,
    original_snapshot,
    result
):
    assert original_documents==original_snapshot
    assert len(result.documents)==3
    assert result.diagnostics.candidate_count==5
    assert result.diagnostics.final_count==3
    original_map={
        document.chunk_id:document
        for document in original_documents
    }
    scores=[
        document.score
        for document in result.documents
    ]
    assert scores==sorted(
        scores,
        reverse=True
    )
    for rank,document in enumerate(
        result.documents,
        start=1
    ):
        original=original_map[document.chunk_id]
        assert document is not original
        assert document.metadata is not original.metadata
        assert document.page_content==original.page_content
        assert document.metadata["source"]==original.metadata["source"]
        assert document.metadata["fusion_score"]==original.metadata["fusion_score"]
        assert document.metadata["pre_rerank_score"]==original.score
        assert document.metadata["reranking_rank"]==rank
        assert document.metadata["reranking_score"]==document.score
        assert document.metadata["retrieval_method"]=="cross_encoder"
        assert "reranking_score" not in original.metadata
    print("\nAll ranking and metadata validations passed.")
def main():
    print("="*80)
    print("CROSS-ENCODER RERANKER INTEGRATION TEST")
    print("="*80)
    reranker=CrossEncoderReranker()
    print(f"Model: {reranker.model_name}")
    print(f"Initialization latency: {reranker.initialization_latency_ms:.3f} ms")
    documents=create_documents()
    original_snapshot=deepcopy(documents)
    query="How do you handle exceptions in Python?"
    reranker.rerank(
        query="Python functions",
        documents=documents[:1],
        top_k=1
    )
    print_original_documents(documents)
    result=reranker.rerank_with_diagnostics(
        query=query,
        documents=documents,
        top_k=3
    )
    print_reranked_documents(result.documents)
    print("\nRERANKING DIAGNOSTICS")
    print("="*80)
    for key,value in asdict(result.diagnostics).items():
        if isinstance(value,float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
    validate_results(
        documents,
        original_snapshot,
        result
    )
    if result.documents[0].chunk_id=="chunk_4":
        print("Qualitative check: Direct answer ranked first.")
    else:
        print("Qualitative warning: Direct answer did not rank first.")
    print("\nEMPTY INPUT VALIDATION")
    empty_result=reranker.rerank_with_diagnostics(
        query=query,
        documents=[],
        top_k=3
    )
    assert empty_result.documents==[]
    assert empty_result.diagnostics.candidate_count==0
    assert empty_result.diagnostics.final_count==0
    assert empty_result.diagnostics.max_score is None
    print("Empty input validation passed.")
    print("\nTRUNCATION VALIDATION")
    long_document=RetrievedDocument(
        chunk_id="long_chunk",
        page_content="Python exception handling. "*300,
        score=0.01,
        metadata={"source":"synthetic_long_document"}
    )
    long_result=reranker.rerank_with_diagnostics(
        query=query,
        documents=[long_document],
        top_k=1
    )
    assert long_result.diagnostics.truncated_pair_count==1
    assert long_result.diagnostics.max_pair_tokens>reranker.max_length
    assert long_result.documents[0].metadata["reranking_truncated"]
    print(f"Original pair tokens: {long_result.diagnostics.max_pair_tokens}")
    print(f"Configured maximum: {reranker.max_length}")
    print("Truncation detection passed.")
    print("\nAll reranker integration validations passed.")
if __name__=="__main__":
    main()
