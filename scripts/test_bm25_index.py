from time import perf_counter
from app.retrieval.bm25_document import BM25Document
from app.retrieval.bm25_index import BM25Index
def create_documents()->list[BM25Document]:
    return [
        BM25Document(
            chunk_id="D1",
            page_content="Python functions are defined using the def keyword.",
            metadata={"framework":"python","topic":"functions","source":"python-docs"}
        ),
        BM25Document(
            chunk_id="D2",
            page_content="FastAPI uses HTTPException to return HTTP errors.",
            metadata={"framework":"fastapi","topic":"error_handling","source":"fastapi-docs"}
        ),
        BM25Document(
            chunk_id="D3",
            page_content="Raise HTTPException with status_code and detail.",
            metadata={"framework":"fastapi","topic":"error_handling","source":"fastapi-docs"}
        ),
        BM25Document(
            chunk_id="D4",
            page_content="FastAPI uses Pydantic BaseModel for request validation.",
            metadata={"framework":"fastapi","topic":"validation","source":"fastapi-docs"}
        ),
        BM25Document(
            chunk_id="D5",
            page_content="Configure CORSMiddleware with allow_origins.",
            metadata={"framework":"fastapi","topic":"cors","source":"fastapi-docs"}
        ),
        BM25Document(
            chunk_id="D6",
            page_content="Python classes use the __init__ method.",
            metadata={"framework":"python","topic":"classes","source":"python-docs"}
        )
    ]
def main():
    documents=create_documents()
    index=BM25Index(k1=1.2,b=0.75)
    index.build(documents)
    print("="*75)
    print("BM25 INDEX STATISTICS")
    print("="*75)
    for key,value in index.get_statistics().items():
        print(f"{key}: {value}")
    print("\n"+"="*75)
    print("TERM STATISTICS")
    print("="*75)
    for term in ["python","fastapi","httpexception","status_code","the"]:
        print(
            f"Term: {term} | "
            f"DF: {index.get_document_frequency(term)} | "
            f"IDF: {index.get_idf(term):.6f}"
        )
    print("\n"+"="*75)
    print("INVERTED INDEX SAMPLE")
    print("="*75)
    for term in ["python","httpexception","status_code"]:
        print(f"{term}: {index.inverted_index.get(term,{})}")
    queries=[
        ("Python functions","D1"),
        ("HTTPException status_code","D3"),
        ("Pydantic BaseModel","D4"),
        ("CORSMiddleware allow_origins","D5"),
        ("__init__ Python classes","D6"),
        ("biryani",None)
    ]
    latencies=[]
    for query,expected_id in queries:
        print("\n"+"="*75)
        print(f"QUERY: {query}")
        start_time=perf_counter()
        results=index.search(query,top_k=3)
        latency=(perf_counter()-start_time)*1000
        latencies.append(latency)
        print(f"Retrieval latency: {latency:.4f} ms")
        if not results:
            print("No matching documents")
        for rank,result in enumerate(results,start=1):
            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result.chunk_id}")
            print(f"Score: {result.score:.6f}")
            print(f"Content: {result.page_content}")
            print(f"Framework: {result.metadata.get('framework')}")
        if expected_id is None:
            assert results==[]
        else:
            assert results
            assert results[0].chunk_id==expected_id
    print("\n"+"="*75)
    print("METADATA FILTER VALIDATION")
    print("="*75)
    results=index.search("Python FastAPI",framework="python")
    assert results
    assert all(
        result.metadata["framework"]=="python"
        for result in results
    )
    print("Framework filter passed")
    results=index.search("HTTPException",topic="error_handling")
    assert results
    assert all(
        result.metadata["topic"]=="error_handling"
        for result in results
    )
    print("Topic filter passed")
    results=index.search("Python FastAPI",source="fastapi-docs")
    assert results
    assert all(
        result.metadata["source"]=="fastapi-docs"
        for result in results
    )
    print("Source filter passed")
    print("\n"+"="*75)
    print("VALIDATION SUMMARY")
    print("="*75)
    print(f"Total documents: {index.total_documents}")
    print(f"Queries tested: {len(queries)}")
    print(f"Average latency: {sum(latencies)/len(latencies):.4f} ms")
    print(f"Maximum latency: {max(latencies):.4f} ms")
    print("All BM25 validations passed successfully.")
if __name__=="__main__":
    main()
