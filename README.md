# Technical Documentation Assistant using RAG

An AI-powered technical documentation assistant built using Retrieval-Augmented Generation (RAG).

The system will allow users to ask questions about technical documentation and receive grounded answers based on the provided documents, along with relevant source citations.

## Project Status

🚧 Under Development

## Planned Features

- Technical document ingestion
- Document parsing and text extraction
- Text cleaning and chunking
- Embedding generation
- Vector database
- Semantic search
- Retrieval-Augmented Generation
- Source citations
- FastAPI backend
- Streamlit interface
- RAG evaluation
- Logging and error handling
- Automated tests
- Docker support

## Architecture

```text
Technical Documents
        ↓
Document Ingestion
        ↓
Text Cleaning
        ↓
Chunking
        ↓
Embeddings
        ↓
Vector Database
        ↓
Retriever
        ↓
Relevant Context
        ↓
LLM
        ↓
Grounded Answer
        ↓
Source Citations


## Lexical Retrieval with BM25
The system implements a custom BM25 lexical retrieval engine alongside
dense semantic retrieval using MiniLM embeddings and Qdrant.

### Features
- Custom technical documentation tokenizer.
- CamelCase, snake_case and acronym decomposition.
- Preservation of complete technical identifiers.
- Inverted index with term-frequency posting lists.
- Precomputed inverse document frequency scores.
- Configurable term-frequency saturation and document-length normalization.
- Heap-based Top-K document ranking.
- Deterministic ranking for equal scores.
- Source, framework and topic metadata filtering.
- Paginated Qdrant corpus extraction without loading vectors.
- Fingerprint-based corpus consistency validation.
- Reusable in-memory index with explicit refresh support.

### BM25 Configuration

| Parameter | Default | Description |
|---|---:|---|
| BM25_K1 | 1.2 | Term frequency saturation |
| BM25_B | 0.75 | Document length normalization |
| BM25_TOP_K | 5 | Default retrieval result count |
| BM25_SCROLL_BATCH_SIZE | 100 | Qdrant pagination batch size |
| BM25_EXPAND_IDENTIFIERS | true | Technical identifier expansion |

### Retrieval Architecture
Qdrant acts as the primary documentation store.
The BM25 corpus loader extracts existing document content and metadata,
preserving the original chunk identifiers.

Semantic retrieval and BM25 retrieval return a common RetrievedDocument
format, enabling deduplication and future hybrid rank fusion.

### Technical Tokenization

Example input:

    HTTPException(status_code=404)

Generated tokens:

    httpexception, http, exception, status_code, status, code, 404

This approach supports both complete identifier matching and
component-level keyword matching.

### Validation

Run tokenizer validation:

    python -m scripts.test_tokenizer

Run BM25 algorithm validation:

    python -m scripts.test_bm25_index

Run actual corpus integration validation:

    python -m scripts.test_bm25_retrieval

Compare semantic and lexical retrieval:

    python -m scripts.compare_retrievers --top-k 5

Run lexical retrieval unit tests:

    python -m pytest tests/test_tokenizer.py tests/test_bm25_index.py tests/test_corpus_loader.py tests/test_bm25_retriever.py tests/test_pool_merger.py -v

### Retrieval Evaluation
BM25 candidates are merged into the existing semantic and topic-based
candidate pool using stable chunk identifiers.

Existing human relevance annotations are preserved during expansion.
Method-specific scores and ranking positions are stored separately.

Expand the candidate pool:

    python -m scripts.expand_bm25_candidates --top-k 5 --dry-run
    python -m scripts.expand_bm25_candidates --top-k 5

Inspect annotation progress:

    python -m scripts.inspect_annotations

Final retrieval comparisons will use a shared human-annotated candidate
pool containing semantic, lexical and hybrid retrieval results.

### Verified Tokenizer Results

| Metric | Result |
|---|---:|
| Unit tests passed | 33 |
| Failed tests | 0 |
| Statement coverage | 100% |

### Current Limitations
- The BM25 index is maintained in memory.
- Corpus changes require an explicit index refresh.
- Concurrent index refresh is not yet thread-safe.
- Fingerprint validation requires corpus traversal.
- Tokenization is primarily optimized for English technical documentation.
- BM25 scores are not directly comparable with cosine similarity scores.
- Final comparative retrieval metrics require complete relevance judgments.


## Retrieval System Architecture

```mermaid
flowchart TD
    A[Python and FastAPI Documentation] --> B[Document Ingestion]
    B --> C[Token-aware Chunking]
    C --> D[MiniLM Embeddings]
    D --> E[(Qdrant Vector Database)]
    Q[User Query] --> F[Semantic Retriever]
    Q --> G[Technical Tokenizer]
    F --> H[Query Embedding]
    H --> E
    E --> I[Semantic Results]
    E --> J[Qdrant Corpus Loader]
    J --> K[BM25 Inverted Index]
    G --> K
    K --> L[BM25 Results]
    I --> M[Common RetrievedDocument Format]
    L --> M
    M --> N[Retrieval Evaluation]
    N --> O[Human Relevance Judgments]
    N --> P[Ranking Metrics]
```

