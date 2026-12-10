import logging
from typing import Callable
from uuid import uuid5, NAMESPACE_URL
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from app.ingestion.document import Document
from app.ingestion.cleaner import clean_text
logger = logging.getLogger(__name__)
class DocumentChunker:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        length_function: Callable[[str], int] = len,
        length_unit: str = "characters"
    ):
        if chunk_size <= 0:
            raise ValueError(
                "Chunk size must be greater than zero"
            )
        if chunk_overlap < 0:
            raise ValueError(
                "Chunk overlap cannot be negative"
            )
        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.length_unit = length_unit
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function,
            separators=["\n\n", "\n", " ", ""],
            strip_whitespace=False,
            is_separator_regex=False
        )
    def chunk_document(
        self,
        document: Document
    ) -> list[Document]:
        cleaned_text = clean_text(
            document.page_content
        )
        if not cleaned_text.strip():
            logger.warning(
                "Skipping empty document: %s",
                document.metadata.get("source", "unknown")
            )
            return []
        texts = self.splitter.split_text(cleaned_text)
        texts = [
            text for text in texts
            if text.strip()
        ]
        chunks = []
        source = document.metadata.get(
            "source",
            "unknown"
        )
        total_chunks = len(texts)
        for index, text in enumerate(texts):
            chunk_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{source}:{index}:{text}"
                )
            )
            measured_length = self.length_function(text)
            metadata = {
                **document.metadata,
                "chunk_id": chunk_id,
                "chunk_index": index,
                "total_chunks": total_chunks,
                "chunk_size": len(text),
                "measured_length": measured_length,
                "length_unit": self.length_unit
            }
            if self.length_unit == "tokens":

                metadata["token_count"] = measured_length
            chunk = Document(
                page_content=text,
                metadata=metadata
            )
            chunks.append(chunk)
        logger.info(
            "Created %d chunks | Unit: %s | Source: %s",
            len(chunks),
            self.length_unit,
            source
        )
        return chunks
    def chunk_documents(
        self,
        documents: list[Document]
    ) -> list[Document]:
        all_chunks = []
        for document in documents:
            chunks = self.chunk_document(document)
            all_chunks.extend(chunks)
        logger.info(
            "Created %d total chunks from %d documents",
            len(all_chunks),
            len(documents)
        )
        return all_chunks