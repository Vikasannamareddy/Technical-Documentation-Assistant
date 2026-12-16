from math import isclose
from time import perf_counter
from app.retrieval.rank_fusion import RankFusion
from app.retrieval.retrieved_document import RetrievedDocument
CONTENTS={
    "A":"FastAPI provides HTTPException for error handling",
    "B":"FastAPI HTTPException status_code",
    "C":"Python exception handling using try and except",
    "D":"HTTP response status codes"
}
def create_document(chunk_id,score):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=CONTENTS[chunk_id],
        score=score,
        metadata={
            "source":"technical-docs",
            "framework":"fastapi" if chunk_id!="C" else "python"
        }
    )
def print_results(results):
    for result in results:
        print(f"\nFusion rank: {result.metadata['fusion_rank']}")
        print(f"Chunk ID: {result.chunk_id}")
        print(f"Fusion score: {result.score:.9f}")
        print(f"Original ranks: {result.metadata['retrieval_ranks']}")
        print(f"Original scores: {result.metadata['retrieval_scores']}")
        print(f"Contributions: {result.metadata['fusion_contributions']}")
        print(f"Content: {result.page_content}")
def main():
    semantic_results=[
        create_document("A",0.92),
        create_document("B",0.87),
        create_document("C",0.79)
    ]
    bm25_results=[
        create_document("B",18.50),
        create_document("D",15.20),
        create_document("A",12.10)
    ]
    rankings={
        "semantic":semantic_results,
        "bm25":bm25_results
    }
    fusion=RankFusion(k=60)
    print("="*80)
    print("STANDARD RECIPROCAL RANK FUSION")
    print("="*80)
    start_time=perf_counter()
    results=fusion.fuse(rankings)
    latency_ms=(perf_counter()-start_time)*1000
    print_results(results)
    expected_order=["B","A","D","C"]
    assert [result.chunk_id for result in results]==expected_order
    expected_scores={
        "A":1/61+1/63,
        "B":1/62+1/61,
        "C":1/63,
        "D":1/62
    }
    for result in results:
        assert isclose(
            result.score,
            expected_scores[result.chunk_id],
            rel_tol=1e-12
        )
    assert len(results)==4
    print(f"\nFusion latency: {latency_ms:.6f} ms")
    print("Standard RRF mathematical validation passed")
    print("\n"+"="*80)
    print("WEIGHTED RECIPROCAL RANK FUSION")
    print("="*80)
    weights={
        "semantic":0.7,
        "bm25":0.3
    }
    weighted_results=fusion.fuse(
        rankings=rankings,
        weights=weights
    )
    print_results(weighted_results)
    assert [result.chunk_id for result in weighted_results]==["A","B","C","D"]
    assert isclose(
        weighted_results[0].score,
        0.7/61+0.3/63,
        rel_tol=1e-12
    )
    print("\nWeighted RRF validation passed")
    print("\n"+"="*80)
    print("TOP-K VALIDATION")
    print("="*80)
    top_results=fusion.fuse(rankings,top_k=2)
    assert [result.chunk_id for result in top_results]==["B","A"]
    print("Top 2:",[result.chunk_id for result in top_results])
    print("Top-K validation passed")
    print("\n"+"="*80)
    print("EMPTY RANKING VALIDATION")
    print("="*80)
    results=fusion.fuse({
        "semantic":semantic_results,
        "bm25":[]
    })
    assert [result.chunk_id for result in results]==["A","B","C"]
    assert fusion.fuse({"semantic":[],"bm25":[]})==[]
    print("Empty ranking validation passed")
    print("\n"+"="*80)
    print("ZERO WEIGHT VALIDATION")
    print("="*80)
    results=fusion.fuse(
        rankings,
        weights={"semantic":1.0,"bm25":0.0}
    )
    assert [result.chunk_id for result in results]==["A","B","C"]
    print("Disabled retrieval method excluded successfully")
    print("\n"+"="*80)
    print("INPUT IMMUTABILITY VALIDATION")
    print("="*80)
    assert semantic_results[0].score==0.92
    assert bm25_results[0].score==18.50
    assert "fusion_score" not in semantic_results[0].metadata
    assert "fusion_score" not in bm25_results[0].metadata
    print("Original retrieval results preserved")
    print("\n"+"="*80)
    print("All rank fusion validations passed.")
    print("="*80)
if __name__=="__main__":
    main()
