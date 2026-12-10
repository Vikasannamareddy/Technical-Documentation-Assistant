import logging
from app.ingestion.document import Document
from app.embeddings.embedder import (LocalEmbedder,EmbeddingError)
from app.embeddings.embedded_document import EmbeddedDocument
logger = logging.getLogger(__name__)
class DocumentEmbedder:
    def __init__(self, embedder: LocalEmbedder):
        self.embedder = embedder
    def embed_documents(
        self,
        chunks: list[Document]
    ) -> list[EmbeddedDocument]:
        if not chunks:
            return []
        # Validate chunk IDs
        chunk_ids = set()
        for index, chunk in enumerate(chunks):
            chunk_id = chunk.metadata.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    f"Missing or invalid chunk ID "
                    f"at index {index}"
                )
            if chunk_id in chunk_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk_id}"
                )
            chunk_ids.add(chunk_id)
        # Extract text from document chunks
        texts = [
            chunk.page_content
            for chunk in chunks
        ]

        # Generate embeddings
        embeddings = self.embedder.embed_texts(texts)

        # Validate embedding count
        if len(embeddings) != len(chunks):
            raise EmbeddingError(
                "Embedding count does not match "
                "document chunk count"
            )
        embedded_documents = []

        # Associate each chunk with its embedding
        for chunk, embedding in zip(
            chunks,
            embeddings,
            strict=True
        ):
            embedded_document = EmbeddedDocument(
                chunk_id=chunk.metadata["chunk_id"],
                page_content=chunk.page_content,
                embedding=embedding,
                metadata={
                    **chunk.metadata,
                    "embedding_model": (
                        self.embedder.model_name
                    ),
                    "embedding_dimensions": (
                        self.embedder.dimensions
                    )
                }
            )

            embedded_documents.append(
                embedded_document
            )

        logger.info(
            "Successfully embedded %d document chunks",
            len(embedded_documents)
        )
        return embedded_documents