from app.generation.groq_client import GroqLLMClient
def main():
    print("="*80)
    print("GROQ GENERATION INTEGRATION TEST")
    print("="*80)
    client=GroqLLMClient()
    try:
        messages=[
            {
                "role":"system",
                "content":(
                    "Answer using only the supplied evidence. "
                    "Cite the evidence using [S1]. "
                    "Keep the answer under 80 words."
                )
            },
            {
                "role":"user",
                "content":(
                    "Question: How does Python handle exceptions?\n"
                    "Evidence [S1]: Python uses try and except "
                    "clauses to handle exceptions."
                )
            }
        ]
        result=client.generate(
            messages=messages,
            max_completion_tokens=1024
        )
        print(f"\nModel: {result.model}")
        print(f"Request ID: {result.request_id}")
        print(f"Finish reason: {result.finish_reason}")
        print("\nANSWER")
        print("-"*80)
        print(result.content)
        print("\nTOKEN USAGE")
        print("-"*80)
        print(f"Prompt tokens: {result.usage.prompt_tokens}")
        print(f"Completion tokens: {result.usage.completion_tokens}")
        print(f"Total tokens: {result.usage.total_tokens}")
        print(f"Latency: {result.latency_ms:.3f} ms")
        assert result.content
        assert result.finish_reason=="stop"
        assert "[S1]" in result.content
        print("\nGROQ GENERATION INTEGRATION TEST PASSED")
    finally:
        client.close()
if __name__=="__main__":
    main()
