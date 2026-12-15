from time import perf_counter
from statistics import mean
from app.ingestion.sources import get_sources
from app.ingestion.web_loader import WebLoader
from app.ingestion.cleaner import clean_text
from app.core.logging import get_logger
logger=get_logger(__name__)
def main():
    start_time=perf_counter()
    selected_topics={
        "control_flow_and_functions",
        "object_oriented_programming",
        "request_body",
        "dependency_injection"
    }
    sources=[source for source in get_sources() if source.topic in selected_topics]
    assert len(sources)==4,"Expected four documentation sources"
    print("="*75)
    print("ADVANCED CONTENT EXTRACTION TEST")
    print("="*75)
    print(f"Selected sources: {len(sources)}")
    with WebLoader(timeout=15,max_retries=3) as loader:
        documents=loader.load_sources(sources)
    print(f"Successfully loaded: {len(documents)}")
    print(f"Failed sources: {len(sources)-len(documents)}")
    assert len(documents)==len(sources),"One or more documentation sources failed"
    required_metadata={
        "source",
        "resolved_url",
        "title",
        "framework",
        "topic",
        "version",
        "fetched_at",
        "character_count",
        "word_count",
        "fetch_latency_seconds"
    }
    for index,document in enumerate(documents,start=1):
        metadata=document.metadata
        print("="*75)
        print(f"DOCUMENT {index}")
        print("="*75)
        print(f"Title: {metadata['title']}")
        print(f"Framework: {metadata['framework']}")
        print(f"Topic: {metadata['topic']}")
        print(f"Version: {metadata['version']}")
        print(f"Source: {metadata['source']}")
        print(f"Characters: {metadata['character_count']}")
        print(f"Words: {metadata['word_count']}")
        print(f"Latency: {metadata['fetch_latency_seconds']:.3f}s")
        print("-"*75)
        print("CONTENT PREVIEW:")
        print(document.page_content[:700])
        print("-"*75)
        assert required_metadata.issubset(metadata),"Missing document metadata"
        assert len(document.page_content.strip())>=100,"Insufficient document content"
        assert metadata["character_count"]==len(document.page_content)
        assert metadata["word_count"]==len(document.page_content.split())
        assert metadata["status_code"]==200
        assert metadata["framework"] in {"python","fastapi"}
        assert "\x00" not in document.page_content
        assert "\u200b" not in document.page_content
        assert clean_text(document.page_content)==document.page_content
        print("Document validations: PASSED")
    print("="*75)
    print("TECHNICAL CONTENT VALIDATION")
    print("="*75)
    documents_by_topic={document.metadata["topic"]:document for document in documents}
    expected_keywords={
        "control_flow_and_functions":["def ","return"],
        "object_oriented_programming":["class ","self"],
        "request_body":["BaseModel","FastAPI"],
        "dependency_injection":["Depends","FastAPI"]
    }
    for topic,keywords in expected_keywords.items():
        document=documents_by_topic[topic]
        for keyword in keywords:
            assert keyword.lower() in document.page_content.lower(),f"Missing keyword '{keyword}' in {topic}"
        print(f"{topic}: PASSED")
    total_characters=sum(len(document.page_content) for document in documents)
    total_words=sum(document.metadata["word_count"] for document in documents)
    latencies=[document.metadata["fetch_latency_seconds"] for document in documents]
    print("="*75)
    print("EXTRACTION SUMMARY")
    print("="*75)
    print(f"Documents loaded: {len(documents)}")
    print(f"Total characters: {total_characters}")
    print(f"Total words: {total_words}")
    print(f"Average document size: {total_characters/len(documents):.2f} characters")
    print(f"Average fetch latency: {mean(latencies):.3f}s")
    print(f"Minimum fetch latency: {min(latencies):.3f}s")
    print(f"Maximum fetch latency: {max(latencies):.3f}s")
    print(f"Total execution time: {perf_counter()-start_time:.3f}s")
    print("="*75)
    print("All content extraction validations passed successfully.")
if __name__=="__main__":
    main()
