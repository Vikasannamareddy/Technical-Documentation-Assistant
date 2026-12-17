from time import perf_counter
from app.context.token_counter import (
    TokenCounter,
    TokenBudgetExceededError
)
def main():
    print("="*80)
    print("GENERATION TOKEN COUNTER SMOKE TEST")
    print("="*80)
    start=perf_counter()
    counter=TokenCounter()
    initialization_ms=(perf_counter()-start)*1000
    print(f"Encoding: {counter.encoding_name}")
    print(f"Context window: {counter.context_window}")
    print(f"Maximum context: {counter.max_context_tokens}")
    print(f"Reserved output: {counter.reserved_output_tokens}")
    print(f"Safety margin: {counter.safety_margin_tokens}")
    print(f"Initialization: {initialization_ms:.3f} ms")
    samples=[
        (
            "Simple English",
            "Python is a programming language."
        ),
        (
            "Technical documentation",
            "Python exceptions allow developers to handle "
            "unexpected runtime errors using try and except blocks."
        ),
        (
            "Python code",
            "def calculate_total(price,quantity):\n"
            "    return price*quantity"
        ),
        (
            "FastAPI code",
            "from fastapi import FastAPI\n"
            "app=FastAPI()\n"
            "@app.get('/')\n"
            "def root():\n"
            "    return {'message':'Hello'}"
        ),
        (
            "Unicode text",
            "Python ప్రోగ్రామింగ్ భాష"
        ),
        (
            "Special-token-like text",
            "<|endoftext|>"
        ),
        (
            "Whitespace",
            "    \n\t"
        ),
        (
            "Empty text",
            ""
        )
    ]
    print("\nTEXT TOKENIZATION")
    print("-"*80)
    for name,text in samples:
        start=perf_counter()
        tokens=counter.count_tokens(text)
        latency_ms=(perf_counter()-start)*1000
        print(f"\nSample: {name}")
        print(f"Characters: {len(text)}")
        print(f"Tokens: {tokens}")
        print(f"Latency: {latency_ms:.3f} ms")
        if tokens>0:
            ratio=len(text)/tokens
            print(f"Characters per token: {ratio:.3f}")
        if text:
            assert tokens>0
        else:
            assert tokens==0
    print("\nMESSAGE TOKEN COUNTING")
    print("-"*80)
    messages=[
        {
            "role":"system",
            "content":(
                "Answer the user's question using only "
                "the supplied documentation."
            )
        },
        {
            "role":"user",
            "content":"How do Python exceptions work?"
        }
    ]
    input_tokens=counter.count_messages(messages)
    print(f"Estimated input tokens: {input_tokens}")
    print(
        f"Estimated message count: "
        f"{counter.message_count_is_estimated}"
    )
    budget=counter.calculate_budget(
        fixed_input_tokens=input_tokens
    )
    print("\nTOKEN BUDGET")
    print("-"*80)
    print(f"Window: {budget.context_window}")
    print(f"Fixed input: {budget.fixed_input_tokens}")
    print(f"Reserved output: {budget.reserved_output_tokens}")
    print(f"Safety margin: {budget.safety_margin_tokens}")
    print(f"Available context: {budget.available_context_tokens}")
    print(f"Effective context: {budget.effective_context_tokens}")
    print(f"Unused capacity: {budget.unused_window_tokens}")
    assert budget.effective_context_tokens<=(
        counter.max_context_tokens
    )
    assert budget.effective_context_tokens<=(
        budget.available_context_tokens
    )
    print("\nDOCUMENT BUDGET VALIDATION")
    print("-"*80)
    document=(
        "Python uses try and except clauses "
        "to handle exceptions."
    )
    document_tokens=counter.count_tokens(document)
    fits=counter.fits_budget(
        document,
        budget.effective_context_tokens
    )
    print(f"Document tokens: {document_tokens}")
    print(f"Fits context budget: {fits}")
    assert fits is True
    print("\nREQUEST BUDGET VALIDATION")
    print("-"*80)
    total=counter.validate_request_budget(messages)
    print(f"Estimated total request tokens: {total}")
    assert total<=counter.context_window
    oversized_messages=[
        {
            "role":"user",
            "content":" hello"*(
                counter.context_window+1
            )
        }
    ]
    try:
        counter.validate_request_budget(
            oversized_messages
        )
    except TokenBudgetExceededError as error:
        print(f"Oversized request correctly rejected: {error}")
    else:
        raise AssertionError(
            "Oversized request was not rejected"
        )
    print("\n"+"="*80)
    print("ALL TOKEN COUNTER SMOKE TESTS PASSED")
    print("="*80)
if __name__=="__main__":
    main()
