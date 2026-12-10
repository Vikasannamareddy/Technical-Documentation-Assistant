import logging
import math
from app.embeddings.embedder import LocalEmbedder
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Vectors must have the same dimensions"
        )
    dot_product = sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )
    norm_a = math.sqrt(
        sum(a * a for a in vector_a)
    )
    norm_b = math.sqrt(
        sum(b * b for b in vector_b)
    )
    if norm_a == 0 or norm_b == 0:
        raise ValueError(
            "Cannot compare zero vectors"
        )
    return dot_product / (norm_a * norm_b)
def main():
    embedder = LocalEmbedder()
    texts = [
        "Python is a programming language.",
        "Python is used to develop software.",
        "Mango is a tropical fruit."
    ]
    print("\n========== SINGLE EMBEDDING ==========")
    embedding = embedder.embed_text(texts[0])
    print("Input:", texts[0])
    print("Dimensions:", len(embedding))
    print("First 10 values:", embedding[:10])
    print("\n========== BATCH EMBEDDINGS ==========")
    embeddings = embedder.embed_texts(texts)
    print("Total input texts:", len(texts))
    print("Total embeddings:", len(embeddings))
    for index, vector in enumerate(embeddings):
        print(
            f"Embedding {index + 1} "
            f"| Dimensions: {len(vector)}"
        )
    print("\n========== SIMILARITY ANALYSIS ==========")
    similar_score = cosine_similarity(
        embeddings[0],
        embeddings[1]
    )
    unrelated_score = cosine_similarity(
        embeddings[0],
        embeddings[2]
    )
    self_score = cosine_similarity(
        embeddings[0],
        embeddings[0]
    )
    print(
        "Python language vs Python software:",
        round(similar_score, 4)
    )
    print(
        "Python language vs Mango:",
        round(unrelated_score, 4)
    )
    print(
        "Python language vs itself:",
        round(self_score, 4)
    )
    print("\n========== VALIDATION ==========")
    assert len(embeddings) == len(texts)
    assert all(
        len(vector) == embedder.dimensions
        for vector in embeddings
    )
    assert math.isclose(
        self_score,
        1.0,
        abs_tol=1e-6
    )
    print("Embedding count validation: PASSED")
    print("Vector dimension validation: PASSED")
    print("Self similarity validation: PASSED")
    if similar_score > unrelated_score:

        print("Semantic similarity check: PASSED")
    else:

        print("Semantic similarity check: NEEDS REVIEW")
if __name__ == "__main__":
    main()