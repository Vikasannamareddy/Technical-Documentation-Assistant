import logging
from app.core.config import get_settings
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
from app.embeddings.embedder import LocalEmbedder
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def main():
    settings = get_settings()
    urls = [
        "https://docs.python.org/3/tutorial/index.html",
        "https://fastapi.tiangolo.com/"
    ]
    # Step 1: Load documents
    loader = WebLoader(timeout=15)
    documents = loader.load_urls(urls)
    if not documents:
        raise SystemExit("No documents loaded")

    # Step 2: Generate chunks
    chunker = DocumentChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )
    chunks = chunker.chunk_documents(documents)
    if not chunks:
        raise SystemExit("No chunks generated")

    # Step 3: Load embedding model
    embedder = LocalEmbedder()
    tokenizer = embedder.model.tokenizer
    max_tokens = embedder.model.max_seq_length
    print("\n========== MODEL INFORMATION ==========")
    print("Embedding model:", embedder.model_name)
    print("Maximum sequence length:", max_tokens)
    print("Embedding dimensions:", embedder.dimensions)

    # Step 4: Analyze token counts
    token_counts = []
    oversized_chunks = []
    print("\n========== CHUNK TOKEN ANALYSIS ==========")
    for index, chunk in enumerate(chunks):
        encoded = tokenizer(
            chunk.page_content,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False
        )
        token_count = len(encoded["input_ids"])
        token_counts.append(token_count)
        status = (
            "OK"
            if token_count <= max_tokens
            else "EXCEEDS LIMIT"
        )
        if token_count > max_tokens:
            oversized_chunks.append({
                "index": index,
                "chunk_id": chunk.metadata["chunk_id"],
                "source": chunk.metadata["source"],
                "tokens": token_count
            })
        print(
            f"Chunk {index + 1:02d} | "
            f"Characters: {len(chunk.page_content):4d} | "
            f"Tokens: {token_count:3d} | "
            f"Status: {status}"
        )

    # Step 5: Print statistics
    print("\n========== TOKEN STATISTICS ==========")
    print("Total chunks:", len(chunks))
    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print(
        "Average tokens:",
        round(sum(token_counts) / len(token_counts), 2)
    )
    print("Model token limit:", max_tokens)
    print(
        "Chunks exceeding limit:",
        len(oversized_chunks)
    )
    print(
        "Oversized chunk percentage:",
        round(
            len(oversized_chunks) / len(chunks) * 100,
            2
        )
    )

    # Step 6: Report oversized chunks
    if oversized_chunks:
        print("\n========== OVERSIZED CHUNKS ==========")
        for chunk in oversized_chunks:
            print(
                f"Chunk: {chunk['index'] + 1} | "
                f"Tokens: {chunk['tokens']} | "
                f"Source: {chunk['source']}"
            )
        print("\nToken limit validation: NEEDS REVIEW")
    else:
        print("\nToken limit validation: PASSED")
if __name__ == "__main__":
    main()