import logging
from datetime import datetime, timezone
import requests
from bs4 import BeautifulSoup
from app.ingestion.document import Document
logger = logging.getLogger(__name__)
class WebLoaderError(Exception):
    """Raised when a web page cannot be loaded or parsed."""
class WebLoader:
    def __init__(self, timeout: int = 15):
        self.timeout = timeout
        self.headers = {
            "User-Agent": (
                "TechnicalDocumentationAssistant/1.0 "
                "(educational RAG project)"
            )
        }
    def load_url(self, url: str) -> Document:
        try:
            logger.info("Fetching documentation URL: %s", url)
            response = requests.get(
                url,
                headers=self.headers,
                timeout=self.timeout
            )
            response.raise_for_status()

        # Detect the response's actual character encoding
            response.encoding = (
                response.apparent_encoding or "utf-8"
            )

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()
            if "text/html" not in content_type:
                raise WebLoaderError(
                    f"Unsupported content type: {content_type}"
                )
            soup = BeautifulSoup(response.text, "html.parser")

            # Remove heading permalink elements
            for element in soup.select("a.headerlink"):
                element.decompose()
            title = (
                soup.title.get_text(" ", strip=True)
                if soup.title
                else "Untitled"
            )
            # Remove elements that do not contain useful documentation
            for element in soup.find_all(
                ["script", "style", "nav", "footer", "header",
                 "aside", "noscript", "svg"]
            ):
                element.decompose()
            # Prefer the main documentation content
            main_content = (
                soup.find("main")
                or soup.find("article")
                or soup.find(attrs={"role": "main"})
                or soup.body
                or soup
            )
            text = main_content.get_text(
                separator=" \n",
                strip=True
            )
            if not text:
                raise WebLoaderError(
                    f"No readable text found at {url}"
                )
            document = Document(
                page_content=text,
                metadata={
                    "source": url,
                    "title": title,
                    "content_type": content_type,
                    "status_code": response.status_code,
                    "fetched_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }
            )
            logger.info(
                "Successfully loaded URL: %s | Characters: %d",
                url,
                len(text)
            )
            return document
        except requests.RequestException as exc:
            logger.exception("HTTP error while loading %s", url)
            raise WebLoaderError(
                f"Failed to fetch {url}: {exc}"
            ) from exc
    def load_urls(self, urls: list[str]) -> list[Document]:
        documents = []
        for url in urls:
            try:
                document = self.load_url(url)
                documents.append(document)
            except WebLoaderError as exc:
                logger.error("Skipping URL: %s", exc)
        return documents
