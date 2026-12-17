import json
import os
from statistics import mean,median
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.context.context_pipeline import ContextPipeline
from app.context.prompt_builder import PromptBuilder
from app.context.token_counter import TokenBudgetExceededError
from app.evaluation.candidate_pool import get_collection_fingerprint
COLLECTION_NAME="technical_documentation_v2"
QUERIES=[
    "How do Python exceptions work?",
    "How do I create a Python virtual environment?",
    "How do list comprehensions work in Python?",
    "How does inheritance work in Python?",
    "How do I define a FastAPI endpoint?",
    "How does dependency injection work in FastAPI?",
    "How do I validate request bodies in FastAPI?",
    "How do I configure CORS in FastAPI?",
    "How do I prepare chicken biryani?",
    "What causes earthquakes?"
]
def validate_result(result,pipeline):
    diagnostics=result.diagnostics
    prompt=result.prompt_result
    context=prompt.context_result
    counter=pipeline.prompt_builder.token_counter
    messages=result.to_messages()
    assert len(messages)==2
    assert messages[0]["role"]=="system"
    assert messages[1]["role"]=="user"
    assert messages[0]["content"]==prompt.system_prompt
    assert messages[1]["content"]==prompt.user_prompt
    assert result.query==context.query
    assert result.has_context==context.has_context
    assert diagnostics.retrieved_document_count<=(
        diagnostics.requested_top_k
    )
    assert (
        diagnostics.selected_document_count
        +diagnostics.filtered_document_count
        ==diagnostics.retrieved_document_count
    )
    assert diagnostics.selected_document_count==len(
        context.documents
    )
    assert diagnostics.filtered_document_count==len(
        context.filtered_documents
    )
    assert diagnostics.context_token_count==(
        counter.count_tokens(
            context.context_text
        )
    )
    assert diagnostics.context_token_count<=(
        context.diagnostics.max_context_tokens
    )
    assert diagnostics.estimated_input_tokens==(
        counter.count_messages(messages)
    )
    assert diagnostics.estimated_total_tokens==(
        diagnostics.estimated_input_tokens
        +diagnostics.reserved_output_tokens
        +diagnostics.token_safety_margin
    )
    assert diagnostics.estimated_total_tokens<=(
        counter.context_window
    )
    assert diagnostics.estimated_total_tokens==(
        counter.validate_request_budget(
            messages=messages,
            reserved_output_tokens=diagnostics.reserved_output_tokens,
            safety_margin_tokens=diagnostics.token_safety_margin
        )
    )
    assert diagnostics.retrieval_latency_ms>=0
    assert diagnostics.prompt_building_latency_ms>=0
    assert diagnostics.total_latency_ms>=(
        diagnostics.retrieval_latency_ms
        +diagnostics.prompt_building_latency_ms
    )
    citation_map=result.get_citation_map()
    expected_ids=[
        f"S{index}"
        for index in range(
            1,len(context.documents)+1
        )
    ]
    assert list(citation_map)==expected_ids
    assert diagnostics.unique_source_count==context.source_count
    assert 0<=diagnostics.document_retention_rate<=1
    if context.has_context:
        assert context.context_text in prompt.user_prompt
        records=context.context_text.split("\n\n")
        assert len(records)==len(context.documents)
        for record,document in zip(
            records,
            context.documents
        ):
            payload=json.loads(record)
            assert payload["citation_id"]==document.citation_id
            assert payload["source"]==document.source
            assert payload["content"]==document.content
            assert citation_map[
                document.citation_id
            ]==document
    else:
        assert context.context_text==""
        assert context.documents==()
        assert citation_map=={}
def print_result(result):
    diagnostics=result.diagnostics
    context=result.prompt_result.context_result
    print("\nPIPELINE DIAGNOSTICS")
    print("-"*80)
    print(f"Query: {result.query}")
    print(f"Has context: {result.has_context}")
    print(
        f"Requested top_k: "
        f"{diagnostics.requested_top_k}"
    )
    print(
        f"Retrieved documents: "
        f"{diagnostics.retrieved_document_count}"
    )
    print(
        f"Selected documents: "
        f"{diagnostics.selected_document_count}"
    )
    print(
        f"Filtered documents: "
        f"{diagnostics.filtered_document_count}"
    )
    print(
        f"Document retention: "
        f"{diagnostics.document_retention_rate:.2%}"
    )
    print(
        f"Unique sources: "
        f"{diagnostics.unique_source_count}"
    )
    print(
        f"Context tokens: "
        f"{diagnostics.context_token_count}"
    )
    print(
        f"Effective context budget: "
        f"{context.diagnostics.max_context_tokens}"
    )
    print(
        f"Estimated input tokens: "
        f"{diagnostics.estimated_input_tokens}"
    )
    print(
        f"Reserved output tokens: "
        f"{diagnostics.reserved_output_tokens}"
    )
    print(
        f"Safety margin: "
        f"{diagnostics.token_safety_margin}"
    )
    print(
        f"Estimated total tokens: "
        f"{diagnostics.estimated_total_tokens}"
    )
    print(
        f"Retrieval latency: "
        f"{diagnostics.retrieval_latency_ms:.3f} ms"
    )
    print(
        f"Prompt building latency: "
        f"{diagnostics.prompt_building_latency_ms:.3f} ms"
    )
    print(
        f"Total pipeline latency: "
        f"{diagnostics.total_latency_ms:.3f} ms"
    )
    print("\nCITATIONS")
    print("-"*80)
    for citation_id,document in result.get_citation_map().items():
        print(
            f"[{citation_id}] "
            f"{document.title}"
        )
        print(f"Source: {document.source}")
        print(f"Original rank: {document.retrieval_rank}")
        print(
            f"Content preview: "
            f"{document.content[:200]}"
        )
    print("\nFILTERED DOCUMENTS")
    print("-"*80)
    for document in context.filtered_documents:
        print(
            f"Rank={document.retrieval_rank} "
            f"Reason={document.reason} "
            f"ID={document.chunk_id}"
        )
    print("\nPipeline validation: PASSED")
def run_case(
    pipeline,
    name,
    query,
    **kwargs
):
    print("\n"+"="*80)
    print(name)
    print("="*80)
    result=pipeline.run(
        query=query,
        **kwargs
    )
    validate_result(
        result,
        pipeline
    )
    print_result(result)
    return result
def run_boundary_tests(pipeline):
    query="How do Python exceptions work?"
    strict=run_case(
        pipeline=pipeline,
        name="STRICT CONTEXT BUDGET",
        query=query,
        max_context_tokens=300
    )
    assert strict.diagnostics.context_token_count<=300
    zero=run_case(
        pipeline=pipeline,
        name="ZERO CONTEXT BUDGET",
        query=query,
        max_context_tokens=0
    )
    assert zero.has_context is False
    assert zero.diagnostics.context_token_count==0
    custom=run_case(
        pipeline=pipeline,
        name="CUSTOM OUTPUT RESERVATION",
        query=query,
        reserved_output_tokens=512,
        safety_margin_tokens=128
    )
    assert custom.diagnostics.reserved_output_tokens==512
    assert custom.diagnostics.token_safety_margin==128
    depth=run_case(
        pipeline=pipeline,
        name="CUSTOM RETRIEVAL DEPTH",
        query=query,
        top_k=3
    )
    assert depth.diagnostics.retrieved_document_count<=3
    empty=run_case(
        pipeline=pipeline,
        name="EMPTY SOURCE FILTER RESULT",
        query=query,
        source="https://example.invalid/nonexistent-document"
    )
    assert empty.diagnostics.retrieved_document_count==0
    assert empty.has_context is False
    print("\nOVERCOMMITTED REQUEST TEST")
    counter=pipeline.prompt_builder.token_counter
    fixed=pipeline.prompt_builder.calculate_fixed_input_tokens(
        query
    )
    output=(
        counter.context_window
        -fixed
        -counter.safety_margin_tokens
        +1
    )
    try:
        pipeline.run(
            query=query,
            reserved_output_tokens=output
        )
    except TokenBudgetExceededError as error:
        print(f"Expected error: {error}")
        print("Overcommitted request: PASSED")
    else:
        raise AssertionError(
            "Expected TokenBudgetExceededError"
        )
    print("\nALL BOUNDARY TESTS PASSED")
def print_summary(results):
    retrieval_latencies=[
        result.diagnostics.retrieval_latency_ms
        for result in results
    ]
    prompt_latencies=[
        result.diagnostics.prompt_building_latency_ms
        for result in results
    ]
    total_latencies=[
        result.diagnostics.total_latency_ms
        for result in results
    ]
    print("\n"+"="*80)
    print("COMPLETE CONTEXT PIPELINE SUMMARY")
    print("="*80)
    print(f"Queries evaluated: {len(results)}")
    print(
        f"Average retrieved documents: "
        f"{mean(result.diagnostics.retrieved_document_count for result in results):.2f}"
    )
    print(
        f"Average selected documents: "
        f"{mean(result.diagnostics.selected_document_count for result in results):.2f}"
    )
    print(
        f"Average context tokens: "
        f"{mean(result.diagnostics.context_token_count for result in results):.2f}"
    )
    print(
        f"Average estimated input tokens: "
        f"{mean(result.diagnostics.estimated_input_tokens for result in results):.2f}"
    )
    print(
        f"Average document retention: "
        f"{mean(result.diagnostics.document_retention_rate for result in results):.2%}"
    )
    print(
        f"Mean retrieval latency: "
        f"{mean(retrieval_latencies):.3f} ms"
    )
    print(
        f"Mean prompt latency: "
        f"{mean(prompt_latencies):.3f} ms"
    )
    print(
        f"Mean total latency: "
        f"{mean(total_latencies):.3f} ms"
    )
    print(
        f"Median total latency: "
        f"{median(total_latencies):.3f} ms"
    )
    print(
        f"Maximum total latency: "
        f"{max(total_latencies):.3f} ms"
    )
    print(
        "Latency measurements exclude LLM generation "
        "and initialization."
    )
    print(
        "Structural validation does not establish "
        "retrieval relevance or answer faithfulness."
    )
def main():
    print("="*80)
    print("COMPLETE CONTEXT PIPELINE INTEGRATION TEST")
    print("="*80)
    previous_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    os.environ["QDRANT_COLLECTION_NAME"]=COLLECTION_NAME
    get_settings.cache_clear()
    vector_store=None
    try:
        initialization_start=perf_counter()
        embedder=LocalEmbedder()
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        initial_count=vector_store.count_points()
        initial_fingerprint=get_collection_fingerprint(
            vector_store
        )
        assert initial_count>0
        semantic_retriever=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        bm25_retriever=BM25Retriever(
            vector_store=vector_store
        )
        bm25_retriever.initialize()
        hybrid_retriever=HybridRetriever.from_settings(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever
        )
        prompt_builder=PromptBuilder()
        pipeline=ContextPipeline(
            retriever=hybrid_retriever,
            prompt_builder=prompt_builder,
            default_top_k=10,
            max_top_k=50
        )
        initialization_ms=(
            perf_counter()-initialization_start
        )*1000
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Collection points: {initial_count}")
        print(
            f"Collection fingerprint: "
            f"{initial_fingerprint}"
        )
        print(
            f"Initialization latency: "
            f"{initialization_ms:.3f} ms"
        )
        print("Reranking enabled: False")
        print("\nWarming up pipeline...")
        warmup=pipeline.run(
            query="Python functions"
        )
        validate_result(
            warmup,
            pipeline
        )
        results=[]
        for index,query in enumerate(
            QUERIES,
            start=1
        ):
            result=run_case(
                pipeline=pipeline,
                name=f"QUERY {index}/{len(QUERIES)}",
                query=query
            )
            results.append(result)
        run_boundary_tests(pipeline)
        print_summary(results)
        final_count=vector_store.count_points()
        final_fingerprint=get_collection_fingerprint(
            vector_store
        )
        assert final_count==initial_count
        assert final_fingerprint==initial_fingerprint
        print(
            f"Collection point count unchanged: "
            f"{final_count==initial_count}"
        )
        print(
            f"Collection fingerprint unchanged: "
            f"{final_fingerprint==initial_fingerprint}"
        )
        print("LLM API calls: 0")
        print(
            "\nALL CONTEXT PIPELINE INTEGRATION TESTS PASSED"
        )
    finally:
        try:
            if vector_store is not None:
                vector_store.close()
        finally:
            if previous_collection is None:
                os.environ.pop(
                    "QDRANT_COLLECTION_NAME",
                    None
                )
            else:
                os.environ["QDRANT_COLLECTION_NAME"]=(
                    previous_collection
                )
            get_settings.cache_clear()
if __name__=="__main__":
    main()
