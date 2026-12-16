
from collections import Counter
from app.retrieval.tokenizer import TechnicalTokenizer
def main():
    tokenizer=TechnicalTokenizer()
    examples=[
        "Python is a programming language.",
        "Use HTTPException(status_code=404) in FastAPI.",
        "Configure CORSMiddleware using allow_origins.",
        "The __init__ method initializes an object.",
        "Use getUserName to retrieve user information.",
        "Pydantic BaseModel validates request data.",
        "Python3 supports HTTP2.",
        "Python Python FastAPI",
        "def create_user(user_id:int):",
        "app.get('/items/{item_id}')"
    ]
    print("="*75)
    print("TECHNICAL TOKENIZER VALIDATION")
    print("="*75)
    for text in examples:
        tokens=tokenizer.tokenize(text)
        print(f"\nInput: {text}")
        print(f"Tokens: {tokens}")
        print(f"Token count: {len(tokens)}")
        print(f"Term frequencies: {dict(Counter(tokens))}")
    assert tokenizer.tokenize("HTTPException")==["httpexception","http","exception"]
    assert tokenizer.tokenize("FastAPI")==["fastapi","fast","api"]
    assert tokenizer.tokenize("status_code")==["status_code","status","code"]
    assert tokenizer.tokenize("__init__")==["__init__","init"]
    assert tokenizer.tokenize("Python Python")==["python","python"]
    assert tokenizer.tokenize("")==[]
    assert tokenizer.tokenize("!@#$")==[]
    assert tokenizer.tokenize("404")==["404"]
    print("\nAll tokenizer validations passed successfully.")
if __name__=="__main__":
    main()
