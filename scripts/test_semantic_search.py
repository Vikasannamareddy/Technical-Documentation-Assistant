import logging
from time import perf_counter
from app.embeddings.embedder import LocalEmbedder
from app.vector_store.qdrant_store import (
    QdrantVectorStore
)
from app.retrieval.semantic_retriever import (
    SemanticRetriever
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
QUERIES = [
    "What is FastAPI?",
    "How does FastAPI validate request data?",
    "How do I define a function in Python?",
    "What are Python lists and dictionaries?",
    "How does FastAPI generate API documentation?",
    "How do I cook chicken biryani?"
]
def display_results(query, results, latency):
    print("\n" + "=" * 75)
    print(f"QUERY: {query}")
    print("=" * 75)
    print(f"Retrieved chunks: {len(results)}")
    print(f"Retrieval latency: {latency:.3f}s")
    if not results:
        print("No relevant documents found.")
        return
    for rank, document in enumerate(
        results,
        start=1
    ):
        print("\n" + "-" * 75)
        print(f"Rank: {rank}")
        print(
            f"Similarity score: "
            f"{document.score:.4f}"
        )
        print(
            f"Source: "
            f"{document.metadata.get('source')}"
        )
        print(
            f"Title: "
            f"{document.metadata.get('title')}"
        )
        print(
            f"Chunk index: "
            f"{document.metadata.get('chunk_index')}"
        )
        print(f"Chunk ID: {document.chunk_id}")
        print(
            f"\nContent preview:\n"
            f"{document.page_content[:350]}"
        )

def main():
    print("\n" + "=" * 75)
    print("SEMANTIC RETRIEVAL TEST")
    print("=" * 75)
    embedder = LocalEmbedder()
    vector_store = QdrantVectorStore()
    try:
        vector_store.ensure_collection()
        total_points = vector_store.count_points()
        print(
            f"\nAvailable document chunks: "
            f"{total_points}"
        )
        assert total_points > 0, (
            "Collection is empty. "
            "Run vector ingestion first."
        )
        retriever = SemanticRetriever(
            embedder=embedder,
            vector_store=vector_store
        )
        # Test 1: Multiple semantic queries
        all_latencies = []
        for query in QUERIES:
            start_time = perf_counter()
            results = retriever.retrieve(
                query=query,
                top_k=5
            )
            latency = (
                perf_counter() - start_time
            )
            all_latencies.append(latency)
            display_results(
                query,
                results,
                latency
            )
            assert len(results) <= 5
            assert results
            assert all(
                document.page_content.strip()
                for document in results
            )
            assert all(
                -1.000001 <= document.score <= 1.000001
                for document in results
            )
            scores = [
                document.score
                for document in results
            ]
            assert scores == sorted(
                scores,
                reverse=True
            )

        # Test 2: Metadata filtering
        print("\n" + "=" * 75)
        print("METADATA FILTERING TEST")
        print("=" * 75)
        source_url = (
            "https://fastapi.tiangolo.com/"
        )
        filtered_results = retriever.retrieve(
            query="What is request validation?",
            top_k=3,
            source=source_url
        )
        assert filtered_results
        assert all(
            document.metadata.get("source")
            == source_url
            for document in filtered_results
        )
        print(
            f"Filtered results: "
            f"{len(filtered_results)}"
        )
        print("Metadata filtering: PASSED")

        # Test 3: Score threshold
        print("\n" + "=" * 75)
        print("SCORE THRESHOLD TEST")
        print("=" * 75)
        threshold = 0.5
        threshold_results = retriever.retrieve(
            query="What is FastAPI?",
            top_k=5,
            score_threshold=threshold
        )
        assert all(
            document.score >= threshold - 1e-6
            for document in threshold_results
        )
        print(
            f"Threshold: {threshold}"
        )
        print(
            f"Results above threshold: "
            f"{len(threshold_results)}"
        )
        print("Score threshold validation: PASSED")

        # Test 4: Empty query validation
        try:
            retriever.retrieve("   ")
        except ValueError:
            print("\nEmpty query validation: PASSED")
        else:
            raise AssertionError(
                "Empty query should be rejected"
            )

        # Test 5: Invalid top-k validation
        try:
            retriever.retrieve(
                query="FastAPI",
                top_k=0
            )
        except ValueError:
            print("Invalid top-k validation: PASSED")
        else:
            raise AssertionError(
                "Invalid top-k should be rejected"
            )

        # Final summary
        average_latency = (
            sum(all_latencies)
            / len(all_latencies)
        )
        print("\n" + "=" * 75)

        print("SEMANTIC RETRIEVAL SUMMARY")
        print("=" * 75)
        print(
            f"Queries tested: "
            f"{len(QUERIES)}"
        )
        print(
            f"Average retrieval latency: "
            f"{average_latency:.3f}s"
        )
        print(
            f"Minimum retrieval latency: "
            f"{min(all_latencies):.3f}s"
        )
        print(
            f"Maximum retrieval latency: "
            f"{max(all_latencies):.3f}s"
        )
        print("\nALL RETRIEVAL VALIDATIONS PASSED")
    finally:
        vector_store.close()

if __name__ == "__main__":
    main()
