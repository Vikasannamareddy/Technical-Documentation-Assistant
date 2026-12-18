import argparse
import os
from statistics import mean
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.context.context_pipeline import ContextPipeline
from app.context.prompt_builder import PromptBuilder
from app.generation.groq_client import GroqLLMClient
from app.generation.answer_generator import AnswerGenerator
from app.services.rag_service import RAGService
from app.evaluation.candidate_pool import get_collection_fingerprint
COLLECTION_NAME="technical_documentation_v2"
QUERIES=[
    "How does Python exception handling work?",
    "How do list comprehensions work in Python?",
    "How do I create a FastAPI endpoint?",
    "How does dependency injection work in FastAPI?",
    "How do I configure CORS in FastAPI?",
    "How do I prepare chicken biryani?"
]
def print_response(result):
    context=result.context_diagnostics
    generation=result.answer_result.diagnostics
    print("\n"+"="*80)
    print(f"QUESTION: {result.query}")
    print("="*80)
    print(f"Status: {result.status}")
    print("\nANSWER")
    print("-"*80)
    print(result.answer)
    print("\nSOURCES")
    print("-"*80)
    for citation in result.citations:
        print(
            f"[{citation.citation_id}] "
            f"{citation.title}"
        )
        print(f"URL: {citation.source}")
        print(f"Chunk ID: {citation.chunk_id}")
    print("\nRETRIEVAL AND CONTEXT")
    print("-"*80)
    print(
        f"Retrieved documents: "
        f"{context.retrieved_document_count}"
    )
    print(
        f"Selected documents: "
        f"{context.selected_document_count}"
    )
    print(f"Context tokens: {context.context_token_count}")
    print("\nGENERATION DIAGNOSTICS")
    print("-"*80)
    print(f"Model: {generation.model}")
    print(f"API called: {generation.api_called}")
    print(f"Finish reason: {generation.finish_reason}")
    print(
        f"Estimated input tokens: "
        f"{generation.estimated_input_tokens}"
    )
    print(
        f"Actual prompt tokens: "
        f"{generation.usage.prompt_tokens}"
    )
    print(
        f"Actual completion tokens: "
        f"{generation.usage.completion_tokens}"
    )
    print(
        f"Actual total tokens: "
        f"{generation.usage.total_tokens}"
    )
    print(
        f"Prompt token difference: "
        f"{generation.prompt_token_difference}"
    )
    print("\nGENERATION ATTEMPTS")
    print("-"*80)
    print(
        f"Generation attempts: "
        f"{generation.generation_attempts}"
    )
    print(
        f"Repair attempts: "
        f"{generation.repair_attempts}"
    )
    print(
        f"Repair succeeded: "
        f"{generation.repair_succeeded}"
    )
    for attempt in generation.attempt_details:
        print(
            f"\nAttempt {attempt.attempt_number}"
        )
        print(f"Status: {attempt.status}")
        print(f"Model: {attempt.model}")
        print(f"Failure reason: {attempt.failure_reason}")
        print(f"Estimated input tokens: {attempt.estimated_input_tokens}")
        print(f"Prompt tokens: {attempt.usage.prompt_tokens}")
        print(f"Completion tokens: {attempt.usage.completion_tokens}")
        print(f"Total tokens: {attempt.usage.total_tokens}")
        print(f"Prompt token difference: {attempt.prompt_token_difference}")
        print(f"LLM latency: {attempt.llm_latency_ms:.3f} ms")
        print(
            f"Validation latency: "
            f"{attempt.citation_validation_latency_ms:.3f} ms"
        )
    print("\nLATENCY")
    print("-"*80)
    print(
        f"Retrieval: "
        f"{context.retrieval_latency_ms:.3f} ms"
    )
    print(
        f"Prompt building: "
        f"{context.prompt_building_latency_ms:.3f} ms"
    )
    print(
        f"LLM generation: "
        f"{generation.llm_latency_ms:.3f} ms"
    )
    print(
        f"Citation validation: "
        f"{generation.citation_validation_latency_ms:.3f} ms"
    )
    print(
        f"End-to-end latency: "
        f"{result.total_latency_ms:.3f} ms"
    )
def validate_response(result):
    assert result.answer.strip()
    assert result.status in (
        "answered",
        "insufficient_evidence"
    )
    if result.status=="answered":
        assert result.citations
        assert result.answer_result.diagnostics.api_called
    else:
        assert result.citations==()
    assert result.total_latency_ms>=0
    assert (
        result.context_diagnostics.selected_document_count
        <=result.context_diagnostics.retrieved_document_count
    )
    assert (
        result.context_diagnostics.selected_document_count
        +result.context_diagnostics.filtered_document_count
        ==result.context_diagnostics.retrieved_document_count
    )
def print_summary(results):
    api_results=[
        result
        for result in results
        if result.answer_result.diagnostics.api_called
    ]
    usage_values=[
        result.answer_result.diagnostics.usage.total_tokens
        for result in api_results
    ]
    differences=[
        result.answer_result.diagnostics.prompt_token_difference
        for result in api_results
        if result.answer_result.diagnostics.prompt_token_difference is not None
    ]
    print("\n"+"="*80)
    print("RAG INTEGRATION SUMMARY")
    print("="*80)
    print(f"Queries evaluated: {len(results)}")
    print(
        f"Answered: "
        f"{sum(result.status=='answered' for result in results)}"
    )
    print(
        f"Abstained: "
        f"{sum(result.status=='insufficient_evidence' for result in results)}"
    )
    print(f"Logical generation requests: {len(api_results)}")
    if all(value is not None for value in usage_values):
        print(f"Total reported tokens: {sum(usage_values)}")
    else:
        print("Total reported tokens: incomplete usage data")
    if differences:
        print(
            f"Mean prompt token difference: "
            f"{mean(differences):.2f}"
        )
        print(
            f"Maximum prompt token difference: "
            f"{max(differences)}"
        )
    if api_results:
        print(
            f"Mean LLM latency: "
            f"{mean(result.answer_result.diagnostics.llm_latency_ms for result in api_results):.3f} ms"
        )
    print(
        f"Mean end-to-end latency: "
        f"{mean(result.total_latency_ms for result in results):.3f} ms"
    )
    print(
        "Note: Valid citation IDs do not establish "
        "answer faithfulness."
    )
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--query",type=str)
    parser.add_argument("--all",action="store_true")
    args=parser.parse_args()
    if args.query is not None and args.all:
        parser.error("Use either --query or --all")
    queries=(
        QUERIES
        if args.all
        else [args.query or QUERIES[0]]
    )
    previous_collection=os.environ.get(
        "QDRANT_COLLECTION_NAME"
    )
    os.environ["QDRANT_COLLECTION_NAME"]=COLLECTION_NAME
    get_settings.cache_clear()
    vector_store=None
    llm_client=None
    try:
        embedder=LocalEmbedder()
        vector_store=QdrantVectorStore()
        vector_store.validate_collection()
        initial_count=vector_store.count_points()
        initial_fingerprint=get_collection_fingerprint(
            vector_store
        )
        assert initial_count>0
        semantic=SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        bm25=BM25Retriever(
            vector_store=vector_store
        )
        bm25.initialize()
        hybrid=HybridRetriever.from_settings(
            semantic_retriever=semantic,
            bm25_retriever=bm25
        )
        pipeline=ContextPipeline(
            retriever=hybrid,
            prompt_builder=PromptBuilder(),
            default_top_k=10,
            max_top_k=50
        )
        llm_client=GroqLLMClient()
        generator=AnswerGenerator(
            llm_client=llm_client
        )
        service=RAGService(
            context_pipeline=pipeline,
            answer_generator=generator
        )
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Collection points: {initial_count}")
        print(f"Model: {llm_client.model_name}")
        print("Warming up retrieval and context pipeline...")
        pipeline.run(
            query="Python functions"
        )
        results=[]
        for query in queries:
            result=service.ask(query=query)
            validate_response(result)
            print_response(result)
            results.append(result)
        print("\nEMPTY CONTEXT TEST")
        empty=service.ask(
            query="Explain Python exceptions",
            max_context_tokens=0
        )
        assert empty.status=="insufficient_evidence"
        assert empty.answer_result.diagnostics.api_called is False
        assert empty.answer_result.diagnostics.usage.total_tokens==0
        print_response(empty)
        print("Empty context validation: PASSED")
        print_summary(results)
        final_count=vector_store.count_points()
        final_fingerprint=get_collection_fingerprint(
            vector_store
        )
        assert final_count==initial_count
        assert final_fingerprint==initial_fingerprint
        print("Collection count unchanged: True")
        print("Collection fingerprint unchanged: True")
        print("\nALL RAG INTEGRATION CHECKS PASSED")
    finally:
        try:
            if llm_client is not None:
                llm_client.close()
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
                    os.environ["QDRANT_COLLECTION_NAME"]=previous_collection
                get_settings.cache_clear()
if __name__=="__main__":
    main()
