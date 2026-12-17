
from math import isfinite
from time import perf_counter
from torch.nn import Identity
from sentence_transformers import CrossEncoder
from app.core.config import get_settings
def load_model():
    settings=get_settings()
    print("="*80)
    print("CROSS-ENCODER MODEL INITIALIZATION")
    print("="*80)
    print(f"Model: {settings.RERANKER_MODEL}")
    print(f"Device: {settings.RERANKER_DEVICE}")
    print(f"Batch size: {settings.RERANKER_BATCH_SIZE}")
    print(f"Maximum length: {settings.RERANKER_MAX_LENGTH}")
    start=perf_counter()
    model=CrossEncoder(
    model_name_or_path=settings.RERANKER_MODEL,
    device=settings.RERANKER_DEVICE,
    max_length=settings.RERANKER_MAX_LENGTH
    )
    elapsed=perf_counter()-start
    print(f"Model loaded in {elapsed:.3f} seconds")
    print(f"Actual model device: {model.device}")
    return model
def score_documents(model,query:str,documents:list[str])->tuple[list[float],float]:
    settings=get_settings()
    pairs=[
        (query,document)
        for document in documents
    ]
    start=perf_counter()
    predictions=model.predict(
        pairs,
        batch_size=settings.RERANKER_BATCH_SIZE,
        show_progress_bar=False,
        activation_fn=Identity(),
        convert_to_numpy=True
    )
    elapsed=(perf_counter()-start)*1000
    scores=[
        float(score)
        for score in predictions
    ]
    if len(scores)!=len(documents):
        raise ValueError("Prediction count mismatch")
    if not all(isfinite(score) for score in scores):
        raise ValueError("Non-finite reranking score detected")
    return scores,elapsed
def display_results(query:str,documents:list[str],scores:list[float],latency_ms:float):
    ranked_documents=sorted(
        zip(documents,scores),
        key=lambda item:item[1],
        reverse=True
    )
    print("\n"+"="*80)
    print(f"Query: {query}")
    print(f"Total documents: {len(documents)}")
    print(f"Inference latency: {latency_ms:.3f} ms")
    print(f"Average time per pair: {latency_ms/len(documents):.3f} ms")
    print("="*80)
    for rank,(document,score) in enumerate(
        ranked_documents,
        start=1
    ):
        print(f"\nRank: {rank}")
        print(f"Raw relevance score: {score:.6f}")
        print(f"Document: {document}")
def main():
    model=load_model()
    print("\nWarming up cross-encoder...")
    score_documents(
        model,
        "Python functions",
        ["A Python function is defined using the def keyword."]
    )
    test_cases=[
        {
            "query":"How do you handle exceptions in Python?",
            "documents":[
                "FastAPI automatically validates request bodies using Pydantic models.",
                "Python handles exceptions using try and except blocks.",
                "Python lists support indexing, slicing and iteration.",
                "The finally clause executes whether an exception occurs or not.",
                "Exception handling allows programs to respond to runtime errors."
            ]
        },
        {
            "query":"How do you return HTTP errors in FastAPI?",
            "documents":[
                "Python dictionaries store key-value pairs.",
                "Raise HTTPException with a status_code and detail to return HTTP errors in FastAPI.",
                "FastAPI supports asynchronous endpoint functions.",
                "HTTPException can be imported from fastapi and raised inside a path operation.",
                "Python virtual environments isolate installed packages."
            ]
        },
        {
            "query":"How do I initialize an object in Python?",
            "documents":[
                "FastAPI applications are initialized using the FastAPI constructor.",
                "The __init__ method initializes a newly created instance of a Python class.",
                "Python supports inheritance between classes.",
                "The __init__ method receives self and optional initialization arguments.",
                "Python functions are declared using the def keyword."
            ]
        },
        {
            "query":"How do I cook chicken biryani?",
            "documents":[
                "FastAPI supports dependency injection.",
                "Python functions can accept positional and keyword arguments.",
                "Qdrant stores vector embeddings for similarity search.",
                "Python exceptions are handled using try and except.",
                "Pydantic validates structured data using type annotations."
            ]
        }
    ]
    latencies=[]
    for test_case in test_cases:
        query=test_case["query"]
        documents=test_case["documents"]
        scores,latency_ms=score_documents(
            model,
            query,
            documents
        )
        latencies.append(latency_ms)
        display_results(
            query,
            documents,
            scores,
            latency_ms
        )
    print("\n"+"="*80)
    print("CROSS-ENCODER SMOKE TEST SUMMARY")
    print("="*80)
    print(f"Queries tested: {len(test_cases)}")
    print(f"Total query-document pairs: {sum(len(case['documents']) for case in test_cases)}")
    print(f"Mean inference latency: {sum(latencies)/len(latencies):.3f} ms")
    print(f"Minimum latency: {min(latencies):.3f} ms")
    print(f"Maximum latency: {max(latencies):.3f} ms")
    print("All prediction count and finite-score validations passed.")
if __name__=="__main__":
    main()