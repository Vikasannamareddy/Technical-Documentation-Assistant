
import pytest
import requests
from unittest.mock import MagicMock
from bs4 import BeautifulSoup
from app.ingestion.web_loader import WebLoader,WebLoaderError
from app.ingestion.sources import DocumentationSource
@pytest.fixture
def loader():
    with WebLoader(min_content_length=10) as instance:
        yield instance
@pytest.fixture
def mock_response():
    response=MagicMock()
    response.status_code=200
    response.url="https://docs.python.org/3.11/tutorial/classes.html"
    response.apparent_encoding="utf-8"
    response.headers={"Content-Type":"text/html; charset=utf-8"}
    response.text="""
    <html>
        <head><title>Python Classes</title></head>
        <body>
            <nav>Navigation noise</nav>
            <div class="body">
                <h1>Python Classes</h1>
                <p>Python classes support object oriented programming.</p>
                <script>Unwanted script</script>
                <!-- Hidden comment -->
                <pre>class Example:
    def greet(self):
        return "Hello"</pre>
            </div>
            <footer>Footer noise</footer>
        </body>
    </html>
    """
    return response
@pytest.fixture
def mocked_loader(loader,mock_response,monkeypatch):
    monkeypatch.setattr(loader.session,"get",MagicMock(return_value=mock_response))
    return loader
def test_successful_loading(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert "Python classes support" in document.page_content
def test_title_extraction(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert document.metadata["title"]=="Python Classes"
def test_source_metadata(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert document.metadata["source"]==mock_response.url
def test_navigation_removal(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert "Navigation noise" not in document.page_content
def test_footer_removal(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert "Footer noise" not in document.page_content
def test_script_removal(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert "Unwanted script" not in document.page_content
def test_comment_removal(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert "Hidden comment" not in document.page_content
def test_code_indentation(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert '    def greet(self):\n        return "Hello"' in document.page_content
def test_character_count(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert document.metadata["character_count"]==len(document.page_content)
def test_word_count(mocked_loader,mock_response):
    document=mocked_loader.load_url(mock_response.url)
    assert document.metadata["word_count"]==len(document.page_content.split())
def test_source_enrichment(mocked_loader,mock_response):
    source=DocumentationSource(mock_response.url,"python","classes","3.11")
    document=mocked_loader.load_source(source)
    assert document.metadata["framework"]=="python"
    assert document.metadata["topic"]=="classes"
    assert document.metadata["version"]=="3.11"
def test_invalid_url(loader):
    with pytest.raises(WebLoaderError,match="Invalid URL"):
        loader.load_url("invalid-url")
def test_http_failure(mocked_loader,mock_response):
    mock_response.raise_for_status.side_effect=requests.HTTPError("HTTP error")
    with pytest.raises(WebLoaderError,match="Failed to fetch"):
        mocked_loader.load_url(mock_response.url)
def test_connection_failure(loader,monkeypatch):
    monkeypatch.setattr(loader.session,"get",MagicMock(side_effect=requests.ConnectionError("Connection failed")))
    with pytest.raises(WebLoaderError,match="Failed to fetch"):
        loader.load_url("https://docs.python.org/")
def test_timeout_failure(loader,monkeypatch):
    monkeypatch.setattr(loader.session,"get",MagicMock(side_effect=requests.Timeout("Timeout")))
    with pytest.raises(WebLoaderError,match="Failed to fetch"):
        loader.load_url("https://docs.python.org/")
def test_unsupported_content_type(mocked_loader,mock_response):
    mock_response.headers={"Content-Type":"application/pdf"}
    with pytest.raises(WebLoaderError,match="Unsupported content type"):
        mocked_loader.load_url(mock_response.url)
def test_insufficient_content(mocked_loader,mock_response):
    mock_response.text="<html><body>Hi</body></html>"
    with pytest.raises(WebLoaderError,match="Insufficient readable content"):
        mocked_loader.load_url(mock_response.url)
def test_fastapi_selector():
    soup=BeautifulSoup('<main>Noise<article class="md-content__inner">Useful content</article></main>',"html.parser")
    content=WebLoader._select_main_content(soup,"https://fastapi.tiangolo.com/tutorial/")
    assert content.get_text()=="Useful content"
def test_fallback_selector():
    soup=BeautifulSoup("<html><body><main>Main content</main></body></html>","html.parser")
    content=WebLoader._select_main_content(soup,"https://example.com/")
    assert content.get_text()=="Main content"
def test_invalid_timeout():
    with pytest.raises(ValueError):
        WebLoader(timeout=0)
def test_invalid_retries():
    with pytest.raises(ValueError):
        WebLoader(max_retries=-1)
def test_invalid_minimum_content():
    with pytest.raises(ValueError):
        WebLoader(min_content_length=0)
def test_session_close(loader,monkeypatch):
    close=MagicMock()
    monkeypatch.setattr(loader.session,"close",close)
    loader.close()
    close.assert_called_once()
def test_multiple_urls_failure_isolation(mocked_loader,mock_response,monkeypatch):
    monkeypatch.setattr(mocked_loader.session,"get",MagicMock(side_effect=[requests.Timeout("Timeout"),mock_response]))
    documents=mocked_loader.load_urls(["https://example.com/",mock_response.url])
    assert len(documents)==1
def test_multiple_sources_failure_isolation(mocked_loader,mock_response,monkeypatch):
    monkeypatch.setattr(mocked_loader.session,"get",MagicMock(side_effect=[requests.Timeout("Timeout"),mock_response]))
    sources=[
        DocumentationSource("https://example.com/","python","failed","3.11"),
        DocumentationSource(mock_response.url,"python","classes","3.11")
    ]
    documents=mocked_loader.load_sources(sources)
    assert len(documents)==1
    assert documents[0].metadata["topic"]=="classes"
def test_retry_configuration(loader):
    retry=loader.session.get_adapter("https://").max_retries
    assert retry.total==3
    assert 429 in retry.status_forcelist
    assert 503 in retry.status_forcelist
    assert "GET" in retry.allowed_methods
