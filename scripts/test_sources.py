
from collections import Counter
from urllib.parse import urlparse
from app.ingestion.sources import get_sources,get_source_urls
def main():
    sources=get_sources()
    urls=get_source_urls()
    python_sources=get_sources("python")
    fastapi_sources=get_sources("fastapi")
    print("="*70)
    print("DOCUMENTATION SOURCE REGISTRY")
    print("="*70)
    print(f"Total sources: {len(sources)}")
    print(f"Python sources: {len(python_sources)}")
    print(f"FastAPI sources: {len(fastapi_sources)}")
    print(f"Unique URLs: {len(set(urls))}")
    print("="*70)
    print("FRAMEWORK DISTRIBUTION")
    framework_counts=Counter(source.framework for source in sources)
    for framework,count in framework_counts.items():
        print(f"{framework}: {count}")
    print("="*70)
    print("DOCUMENTATION SOURCES")
    for index,source in enumerate(sources,start=1):
        print(f"{index}. {source.framework.upper()} | {source.topic}")
        print(f"   Version: {source.version}")
        print(f"   URL: {source.url}")
    assert len(sources)==30,"Expected 30 documentation sources"
    assert len(python_sources)==15,"Expected 15 Python sources"
    assert len(fastapi_sources)==15,"Expected 15 FastAPI sources"
    assert len(urls)==len(set(urls)),"Duplicate URLs detected"
    assert all(urlparse(url).scheme=="https" and urlparse(url).netloc for url in urls),"Invalid HTTPS URL"
    assert all(source.topic.strip() for source in sources),"Empty topic detected"
    assert all(source.version.strip() for source in sources),"Empty version detected"
    assert get_sources("PYTHON")==python_sources
    assert get_sources("unknown")==[]
    assert get_source_urls("python")==[source.url for source in python_sources]
    print("="*70)
    print("All source registry validations passed successfully.")
if __name__=="__main__":
    main()
