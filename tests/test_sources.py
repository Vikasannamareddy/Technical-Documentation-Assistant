import pytest
from dataclasses import FrozenInstanceError
from urllib.parse import urlparse
from app.ingestion.sources import get_sources,get_source_urls
def test_total_sources():
    assert len(get_sources())==30
def test_python_sources():
    sources=get_sources("python")
    assert len(sources)==15
    assert all(source.framework=="python" for source in sources)
def test_fastapi_sources():
    sources=get_sources("fastapi")
    assert len(sources)==15
    assert all(source.framework=="fastapi" for source in sources)
def test_unique_urls():
    urls=get_source_urls()
    assert len(urls)==len(set(urls))
def test_valid_https_urls():
    for url in get_source_urls():
        parsed=urlparse(url)
        assert parsed.scheme=="https"
        assert parsed.netloc
def test_case_insensitive_filter():
    assert get_sources("PYTHON")==get_sources("python")
def test_whitespace_filter():
    assert get_sources(" python ")==get_sources("python")
def test_unknown_framework():
    assert get_sources("unknown")==[]
def test_source_topics():
    assert all(source.topic.strip() for source in get_sources())
def test_python_version():
    assert all(source.version=="3.11" for source in get_sources("python"))
def test_source_immutability():
    source=get_sources()[0]
    with pytest.raises(FrozenInstanceError):
        source.framework="fastapi"
def test_returned_list_independence():
    sources=get_sources()
    sources.clear()
    assert len(get_sources())==30
def test_filtered_urls():
    assert get_source_urls("python")==[source.url for source in get_sources("python")]
