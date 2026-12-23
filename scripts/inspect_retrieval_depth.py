import argparse
from contextlib import ExitStack
from time import perf_counter
from app.core.config import get_settings
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.retrieval.semantic_retriever import SemanticRetriever
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.relevance_gate import SemanticRelevanceGate
from app.context.context_pipeline import ContextPipeline
from app.context.prompt_builder import PromptBuilder
DEFAULT_QUERY="How does FastAPI validate integer path parameters?"
def parse_arguments():
    parser=argparse.ArgumentParser(
        description="Inspect retrieval depth and selected context"
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY
    )
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=[5,10,20]
    )
    args=parser.parse_args()
    if not args.query.strip():
        parser.error("Query cannot be empty")
    if any(depth<1 or depth>50 for depth in args.depths):
        parser.error("Depths must be between 1 and 50")
    args.depths=sorted(set(args.depths))
    return args
def print_heading(title):
    print("\n"+"="*90)
    print(title)
    print("="*90)
def build_components(resources):
    settings=get_settings()
    print("Initializing embedding model...")
    embedder=LocalEmbedder()
    print("Connecting to Qdrant...")
    vector_store=QdrantVectorStore()
    resources.callback(vector_store.close)
    vector_store.validate_collection()
    point_count=vector_store.count_points()
    if point_count<=0:
        raise RuntimeError("Qdrant collection is empty")
    print(f"Collection: {vector_store.collection_name}")
    print(f"Total points: {point_count}")
    semantic=SemanticRetriever(
        embedder=embedder,
        vector_store=vector_store
    )
    print("Initializing BM25 retriever...")
    bm25=BM25Retriever(
        vector_store=vector_store
    )
    bm25.initialize()
    hybrid=HybridRetriever.from_settings(
        semantic_retriever=semantic,
        bm25_retriever=bm25
    )
    selected_retriever=hybrid
    if settings.RELEVANCE_GATE_ENABLED:
        if settings.RELEVANCE_GATE_MIN_SCORE is None:
            raise RuntimeError(
                "Relevance gate threshold is missing"
            )
        selected_retriever=SemanticRelevanceGate(
            semantic_retriever=semantic,
            hybrid_retriever=hybrid,
            min_score=settings.RELEVANCE_GATE_MIN_SCORE
        )
    pipeline=ContextPipeline(
        retriever=selected_retriever,
        prompt_builder=PromptBuilder(),
        default_top_k=10,
        max_top_k=50
    )
    return semantic,selected_retriever,pipeline
def print_retrieved_documents(documents):
    print(f"Retrieved documents: {len(documents)}")
    for rank,document in enumerate(documents,start=1):
        metadata=document.metadata
        content=document.page_content
        print("-"*90)
        print(f"Rank: {rank}")
        print(f"Score: {document.score}")
        print(f"Source: {metadata.get('source','Unknown')}")
        print(f"Title: {metadata.get('title','Unknown')}")
        print(f"Topic: {metadata.get('topic','Unknown')}")
        print(f"Content preview: {content[:250]}")
def extract_context_result(result):
    prompt_result=getattr(
        result,
        "prompt_result",
        result
    )
    context_result=getattr(
        prompt_result,
        "context_result",
        None
    )
    if context_result is None:
        raise TypeError(
            f"Unable to locate context result in "
            f"{type(result).__name__}. "
            "Inspect the ContextPipeline.run return type."
        )
    return context_result
def print_selected_documents(context_result):
    print_heading("SELECTED CONTEXT DOCUMENTS")
    print(f"Selected documents: {len(context_result.documents)}")
    print(f"Unique sources: {context_result.source_count}")
    for document in context_result.documents:
        print("-"*90)
        print(f"Citation: {document.citation_id}")
        print(f"Chunk ID: {document.chunk_id}")
        print(f"Retrieval rank: {document.retrieval_rank}")
        print(f"Retrieval score: {document.retrieval_score}")
        print(f"Source: {document.source}")
        print(f"Topic: {document.topic}")
        print(f"Tokens: {document.token_count}")
        print("\nCONTENT:")
        print(document.content)
    print_heading("CONTEXT FILTERING DIAGNOSTICS")
    diagnostics=context_result.diagnostics
    print(f"Input documents: {diagnostics.input_document_count}")
    print(f"Selected documents: {diagnostics.selected_document_count}")
    print(f"Filtered documents: {diagnostics.filtered_document_count}")
    print(f"Exact duplicates: {diagnostics.exact_duplicate_count}")
    print(f"Near duplicates: {diagnostics.near_duplicate_count}")
    print(f"Budget exclusions: {diagnostics.budget_excluded_count}")
    print(
        f"Document limit exclusions: "
        f"{diagnostics.document_limit_excluded_count}"
    )
    print(
        f"Context tokens: "
        f"{diagnostics.context_token_count}"
        f"/{diagnostics.max_context_tokens}"
    )
    for document in context_result.filtered_documents:
        print(
            f"Excluded chunk: {document.chunk_id} | "
            f"Rank: {document.retrieval_rank} | "
            f"Reason: {document.reason}"
        )
def inspect_depth(query,depth,retriever,pipeline):
    print_heading(f"RETRIEVAL DEPTH={depth}")
    started_at=perf_counter()
    documents=retriever.retrieve(
        query=query,
        top_k=depth
    )
    retrieval_latency=(perf_counter()-started_at)*1000
    print_retrieved_documents(documents)
    started_at=perf_counter()
    result=pipeline.run(
        query=query,
        top_k=depth
    )
    pipeline_latency=(perf_counter()-started_at)*1000
    context_result=extract_context_result(result)
    print_selected_documents(context_result)
    return {
        "depth":depth,
        "retrieved":len(documents),
        "selected":len(context_result.documents),
        "sources":context_result.source_count,
        "context_tokens":context_result.diagnostics.context_token_count,
        "retrieval_latency_ms":retrieval_latency,
        "pipeline_latency_ms":pipeline_latency
    }
def print_summary(results):
    print_heading("RETRIEVAL DEPTH COMPARISON")
    print(
        f"{'Depth':>8}"
        f"{'Retrieved':>12}"
        f"{'Selected':>12}"
        f"{'Sources':>10}"
        f"{'Tokens':>10}"
        f"{'Retrieval(ms)':>18}"
        f"{'Pipeline(ms)':>18}"
    )
    for result in results:
        print(
            f"{result['depth']:>8}"
            f"{result['retrieved']:>12}"
            f"{result['selected']:>12}"
            f"{result['sources']:>10}"
            f"{result['context_tokens']:>10}"
            f"{result['retrieval_latency_ms']:>18.3f}"
            f"{result['pipeline_latency_ms']:>18.3f}"
        )
    print("\nGroq generation calls: 0")
    print("Retrieval inspection completed successfully.")
def main():
    args=parse_arguments()
    print_heading("RETRIEVAL DEPTH INSPECTION")
    print(f"Query: {args.query}")
    print(f"Candidate depths: {args.depths}")
    settings=get_settings()
    print(f"Relevance gate: {settings.RELEVANCE_GATE_ENABLED}")
    print(f"Gate threshold: {settings.RELEVANCE_GATE_MIN_SCORE}")
    with ExitStack() as resources:
        semantic,retriever,pipeline=build_components(resources)
        print_heading("SEMANTIC RELEVANCE CHECK")
        semantic_results=semantic.retrieve(
            query=args.query,
            top_k=1
        )
        if semantic_results:
            print(
                f"Best semantic score: "
                f"{semantic_results[0].score:.6f}"
            )
        else:
            print("No semantic results")
        print("\nWarming up pipeline...")
        pipeline.run(
            query="Python functions",
            top_k=5
        )
        results=[]
        for depth in args.depths:
            results.append(
                inspect_depth(
                    query=args.query,
                    depth=depth,
                    retriever=retriever,
                    pipeline=pipeline
                )
            )
        print_summary(results)
if __name__=="__main__":
    main()