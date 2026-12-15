
import logging
import re
from datetime import datetime,timezone
from time import perf_counter
from urllib.parse import urlparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup,NavigableString,Tag,Comment
from app.ingestion.document import Document
from app.ingestion.sources import DocumentationSource
from app.ingestion.cleaner import clean_text
logger=logging.getLogger(__name__)
class WebLoaderError(Exception):
    """Raised when a web page cannot be loaded or parsed."""
class WebLoader:
    def __init__(self,timeout:int=15,max_retries:int=3,min_content_length:int=100):
        if timeout<=0:
            raise ValueError("Timeout must be greater than zero")
        if max_retries<0:
            raise ValueError("Maximum retries cannot be negative")
        if min_content_length<=0:
            raise ValueError("Minimum content length must be greater than zero")
        self.timeout=timeout
        self.min_content_length=min_content_length
        self.headers={
            "User-Agent":"TechnicalDocumentationAssistant/1.0 (educational RAG project)"
        }
        self.session=requests.Session()
        self.session.headers.update(self.headers)
        retry_strategy=Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            status=max_retries,
            backoff_factor=1,
            status_forcelist=[429,500,502,503,504],
            allowed_methods=frozenset(["GET"]),
            respect_retry_after_header=True,
            raise_on_status=False
        )
        adapter=HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://",adapter)
        self.session.mount("http://",adapter)
    def load_url(self,url:str)->Document:
        start_time=perf_counter()
        parsed_url=urlparse(url)
        if parsed_url.scheme not in {"http","https"} or not parsed_url.netloc:
            raise WebLoaderError(f"Invalid URL: {url}")
        try:
            logger.info("Fetching documentation URL: %s",url)
            response=self.session.get(url,timeout=self.timeout)
            response.raise_for_status()
            response.encoding=response.apparent_encoding or "utf-8"
            content_type=response.headers.get("Content-Type","").lower()
            if "text/html" not in content_type:
                raise WebLoaderError(f"Unsupported content type: {content_type}")
            soup=BeautifulSoup(response.text,"html.parser")
            title=soup.title.get_text(" ",strip=True) if soup.title else "Untitled"
            main_content=self._select_main_content(soup,response.url)
            self._remove_noise(main_content)
            extracted_text=self._extract_text(main_content)
            cleaned_text=clean_text(extracted_text)
            if len(cleaned_text.strip())<self.min_content_length:
                raise WebLoaderError(f"Insufficient readable content at {url}")
            elapsed_time=perf_counter()-start_time
            metadata={
                "source":url,
                "resolved_url":response.url,
                "title":title,
                "content_type":content_type,
                "status_code":response.status_code,
                "fetched_at":datetime.now(timezone.utc).isoformat(),
                "character_count":len(cleaned_text),
                "word_count":len(cleaned_text.split()),
                "fetch_latency_seconds":round(elapsed_time,3)
            }
            logger.info("Loaded URL: %s | Characters: %d | Words: %d | Latency: %.3fs",url,len(cleaned_text),metadata["word_count"],elapsed_time)
            return Document(page_content=cleaned_text,metadata=metadata)
        except requests.RequestException as exc:
            logger.error("HTTP error while loading %s: %s",url,type(exc).__name__)
            raise WebLoaderError(f"Failed to fetch {url}: {exc}") from exc
    def load_source(self,source:DocumentationSource)->Document:
        document=self.load_url(source.url)
        document.metadata.update({
            "framework":source.framework,
            "topic":source.topic,
            "version":source.version
        })
        return document
    def load_urls(self,urls:list[str])->list[Document]:
        documents=[]
        for url in urls:
            try:
                documents.append(self.load_url(url))
            except WebLoaderError as exc:
                logger.error("Skipping URL: %s",exc)
        return documents
    def load_sources(self,sources:list[DocumentationSource])->list[Document]:
        documents=[]
        for source in sources:
            try:
                documents.append(self.load_source(source))
            except WebLoaderError as exc:
                logger.error("Skipping source: %s | Error: %s",source.url,exc)
        logger.info("Source ingestion completed | Requested: %d | Successful: %d | Failed: %d",len(sources),len(documents),len(sources)-len(documents))
        return documents
    @staticmethod
    def _select_main_content(soup:BeautifulSoup,url:str)->Tag:
        hostname=urlparse(url).hostname or ""
        if hostname=="docs.python.org":
            content=soup.select_one("div.body")
            if content is not None:
                return content
        if hostname=="fastapi.tiangolo.com":
            content=soup.select_one("article.md-content__inner")
            if content is not None:
                return content
        return soup.find("main") or soup.find("article") or soup.find(attrs={"role":"main"}) or soup.body or soup
    @staticmethod
    def _remove_noise(element:Tag)->None:
        selectors=[
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "svg",
            "button",
            "a.headerlink",
            ".headerlink",
            ".sphinxsidebar",
            ".related",
            ".md-sidebar",
            ".md-footer",
            ".md-header",
            ".md-search",
            ".md-source",
            ".md-content__button",
            ".md-clipboard",
            ".md-nav",
            ".linenodiv",
            ".linenos"
        ]
        for node in element.select(",".join(selectors)):
            if node.parent is not None:
                node.decompose()
        for comment in element.find_all(string=lambda text:isinstance(text,Comment)):
            comment.extract()
    @staticmethod
    def _extract_text(element:Tag)->str:
        block_tags={
            "h1","h2","h3","h4","h5","h6",
            "p","li","blockquote","tr","div",
            "section","article","ul","ol","table",
            "dl","dt","dd"
        }
        parts=[]
        def walk(node):
            if isinstance(node,Comment):
                return
            if isinstance(node,NavigableString):
                text=re.sub(r"\s+"," ",str(node))
                if text:
                    parts.append(text)
                return
            if not isinstance(node,Tag):
                return
            if node.name=="pre":
                parts.append("\n\n")
                parts.append(node.get_text())
                parts.append("\n\n")
                return
            if node.name=="br":
                parts.append("\n")
                return
            if node.name in block_tags:
                parts.append("\n\n")
            if node.name=="li":
                parts.append("- ")
            for child in node.children:
                walk(child)
            if node.name in {"td","th"}:
                parts.append(" | ")
            if node.name in block_tags:
                parts.append("\n\n")
        walk(element)
        return "".join(parts)
    def close(self)->None:
        self.session.close()
        logger.info("WebLoader HTTP session closed")
    def __enter__(self):
        return self
    def __exit__(self,exc_type,exc_value,traceback):
        self.close()
