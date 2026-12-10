import logging
from app.core.config import get_settings
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def calculate_overlap(
    previous_text: str,
    current_text: str,
    max_overlap: int
) -> int:
    limit = min(
        len(previous_text),
        len(current_text),
        max_overlap
    )
    for size in range(limit, 0, -1):
        if previous_text[-size:] == current_text[:size]:
            return size
    return 0
def main():
    # Load application settings
    settings = get_settings()
    # Documentation URLs
    urls = [
        "https://docs.python.org/3/tutorial/index.html",
        "https://fastapi.tiangolo.com/"
    ]
    # Load documents
    loader = WebLoader(timeout=15)
    documents = loader.load_urls(urls)
    if not documents:
        raise SystemExit("No documents loaded")
    # Initialize chunker
    chunker = DocumentChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    # Generate chunks
    chunks = chunker.chunk_documents(documents)
    if not chunks:
        raise SystemExit("No chunks generated")
    # Chunking statistics
    print("\n========== CHUNKING RESULTS ==========")
    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))
    sizes = [
        len(chunk.page_content)
        for chunk in chunks
    ]
    print("Minimum chunk size:", min(sizes))
    print("Maximum chunk size:", max(sizes))
    print(
        "Average chunk size:",
        round(sum(sizes) / len(sizes), 2)
    )
    # Display sample chunks
    print("\n========== SAMPLE CHUNKS ==========")
    for index, chunk in enumerate(
        chunks[:3],
        start=1
    ):
        print(f"\nChunk {index}")
        print(
            "Chunk ID:",
            chunk.metadata["chunk_id"]
        )
        print(
            "Source:",
            chunk.metadata["source"]
        )
        print(
            "Chunk index:",
            chunk.metadata["chunk_index"]
        )
        print(
            "Total chunks in document:",
            chunk.metadata["total_chunks"]
        )
        print(
            "Chunk size:",
            chunk.metadata["chunk_size"]
        )
        print("\nContent:")
        print(chunk.page_content)

        print("-" * 60)
    # Validate generated chunks
    print("\n========== VALIDATION ==========")
    assert all(
        size <= settings.CHUNK_SIZE
        for size in sizes
    ), "Chunk size exceeded configured limit"
    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]
    assert len(chunk_ids) == len(
        set(chunk_ids)
    ), "Duplicate chunk IDs detected"
    assert all(
        chunk.page_content.strip()
        for chunk in chunks
    ), "Empty chunks detected"
    print("Chunk size validation: PASSED")
    print("Unique chunk IDs validation: PASSED")
    print("Non-empty chunks validation: PASSED")
    # Analyze actual chunk overlap
    print("\n========== OVERLAP ANALYSIS ==========")
    overlaps = []
    for index in range(1, len(chunks)):
        previous = chunks[index - 1]
        current = chunks[index]
        # Compare only chunks from the same document
        if (
            previous.metadata["source"]
            != current.metadata["source"]
        ):
            continue
        overlap = calculate_overlap(
            previous.page_content,
            current.page_content,
            settings.CHUNK_OVERLAP
        )
        overlaps.append(overlap)
        print(
            f"Chunk {previous.metadata['chunk_index']} "
            f"-> {current.metadata['chunk_index']} "
            f"| Overlap: {overlap} characters"
        )
    # Display overlap statistics
    if overlaps:
        print(
            "\nConfigured overlap:",
            settings.CHUNK_OVERLAP
        )
        print("Total chunk pairs:", len(overlaps))
        print("Minimum overlap:", min(overlaps))
        print("Maximum overlap:", max(overlaps))
        print("Average overlap:",round(sum(overlaps)/len(overlaps),2))
        print("Pairs with zero overlap:",overlaps.count(0))
    else:
        print("No adjacent chunk pairs to compare")
if __name__ == "__main__":
    main()