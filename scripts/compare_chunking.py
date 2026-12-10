import logging
from app.core.config import get_settings
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
from app.embeddings.embedder import LocalEmbedder
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logging.getLogger("httpx").setLevel(logging.WARNING)
def analyze_chunks(
    name,
    chunks,
    embedder
):
    if not chunks:
        raise ValueError("No chunks available")
    max_tokens = embedder.get_max_sequence_length()
    token_counts = [
        embedder.count_tokens(
            chunk.page_content,
            add_special_tokens=True
        )
        for chunk in chunks
    ]
    oversized = [
        count
        for count in token_counts
        if count > max_tokens
    ]
    print(f"\n========== {name} ==========")
    print("Total chunks:", len(chunks))
    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print("Average tokens:",round(sum(token_counts) / len(token_counts),2))
    print("Oversized chunks:", len(oversized))
    print("Oversized percentage:",round(len(oversized) / len(chunks) * 100,2))
    print("\nChunk details:")
    for index, count in enumerate(
        token_counts,
        start=1
    ):
        status = (
            "OK"
            if count <= max_tokens
            else "EXCEEDS LIMIT"
        )
        print(
            f"Chunk {index:02d} | "
            f"Tokens: {count:3d} | "
            f"Status: {status}"
        )
    return {
        "total_chunks": len(chunks),
        "oversized_chunks": len(oversized),
        "maximum_tokens": max(token_counts)
    }
def main():
    settings = get_settings()
    urls = [
        "https://docs.python.org/3/tutorial/index.html",
        "https://fastapi.tiangolo.com/"
    ]
    loader = WebLoader(timeout=15)
    documents = loader.load_urls(urls)
    if not documents:
        raise SystemExit("No documents loaded")
    embedder = LocalEmbedder()
    # Previous character-based approach
    character_chunker = DocumentChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    character_chunks = (
        character_chunker.chunk_documents(documents)
    )
    # New tokenizer-aware approach
    token_chunker = DocumentChunker(
        chunk_size=settings.CHUNK_SIZE_TOKENS,
        chunk_overlap=settings.CHUNK_OVERLAP_TOKENS,
        length_function=embedder.count_tokens,
        length_unit="tokens"
    )
    token_chunks = (
        token_chunker.chunk_documents(documents)
    )

    # Analyze both approaches
    old_results = analyze_chunks(
        "CHARACTER-BASED CHUNKING",
        character_chunks,
        embedder
    )
    new_results = analyze_chunks(
        "TOKEN-BASED CHUNKING",
        token_chunks,
        embedder
    )
    print("\n========== FINAL COMPARISON ==========")
    print("Previous chunk count:",old_results["total_chunks"])
    print("New chunk count:",new_results["total_chunks"])
    print("Previous oversized chunks:",old_results["oversized_chunks"])
    print( "New oversized chunks:",new_results["oversized_chunks"])
    assert new_results["oversized_chunks"] == 0, (
        "Token-based chunks still exceed model limit"
    )
    print("\nToken limit validation: PASSED")

if __name__ == "__main__":
    main()