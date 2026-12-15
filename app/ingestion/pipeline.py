import logging
from datetime import datetime,timezone
from time import perf_counter
from app.ingestion.sources import DocumentationSource
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
from app.embeddings.document_embedder import DocumentEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.ingestion.ingestion_result import SourceIngestionResult,IngestionReport
logger=logging.getLogger(__name__)
class IngestionPipeline:
    def __init__(self,loader:WebLoader,chunker:DocumentChunker,document_embedder:DocumentEmbedder,vector_store:QdrantVectorStore):
        self.loader=loader
        self.chunker=chunker
        self.document_embedder=document_embedder
        self.vector_store=vector_store
    def ingest_source(self,source:DocumentationSource)->SourceIngestionResult:
        start_time=perf_counter()
        result=SourceIngestionResult(
            source=source.url,
            framework=source.framework,
            topic=source.topic,
            status="failed"
        )
        stage="fetch"
        stage_start=perf_counter()
        try:
            logger.info("Starting ingestion | Framework: %s | Topic: %s",source.framework,source.topic)
            document=self.loader.load_source(source)
            result.fetch_latency=perf_counter()-stage_start
            result.characters=len(document.page_content)
            stage="chunking"
            stage_start=perf_counter()
            chunks=self.chunker.chunk_document(document)
            result.chunking_latency=perf_counter()-stage_start
            result.chunks=len(chunks)
            if not chunks:
                raise ValueError("No chunks generated from document")
            stage="embedding"
            stage_start=perf_counter()
            embedded_documents=self.document_embedder.embed_documents(chunks)
            result.embedding_latency=perf_counter()-stage_start
            result.embeddings=len(embedded_documents)
            if result.embeddings!=result.chunks:
                raise ValueError("Embedding count does not match chunk count")
            stage="upsert"
            stage_start=perf_counter()
            result.upserted_points=self.vector_store.upsert_documents(embedded_documents)
            result.upsert_latency=perf_counter()-stage_start
            if result.upserted_points!=result.embeddings:
                raise ValueError("Upserted point count does not match embedding count")
            result.status="success"
            logger.info("Source ingestion successful | Topic: %s | Chunks: %d | Points: %d",source.topic,result.chunks,result.upserted_points)
        except Exception as exc:
            result.error=f"{stage}: {type(exc).__name__}: {exc}"
            logger.exception("Source ingestion failed | URL: %s | Stage: %s",source.url,stage)
        finally:
            elapsed=perf_counter()-stage_start
            if result.status=="failed":
                if stage=="fetch":
                    result.fetch_latency=elapsed
                elif stage=="chunking":
                    result.chunking_latency=elapsed
                elif stage=="embedding":
                    result.embedding_latency=elapsed
                elif stage=="upsert":
                    result.upsert_latency=elapsed
            result.total_latency=perf_counter()-start_time
        return result
    def run(self,sources:list[DocumentationSource])->IngestionReport:
        if not sources:
            raise ValueError("No documentation sources provided")
        urls=[source.url for source in sources]
        if len(urls)!=len(set(urls)):
            raise ValueError("Duplicate documentation source URLs")
        start_time=perf_counter()
        report=IngestionReport(
            collection_name=self.vector_store.collection_name,
            started_at=datetime.now(timezone.utc).isoformat(),
            total_sources=len(sources)
        )
        self.vector_store.ensure_collection()
        report.points_before=self.vector_store.count_points()
        logger.info("Ingestion pipeline started | Sources: %d | Collection: %s",len(sources),report.collection_name)
        for index,source in enumerate(sources,start=1):
            logger.info("Processing source %d/%d | %s",index,len(sources),source.topic)
            result=self.ingest_source(source)
            report.results.append(result)
            if result.status=="success":
                report.successful_sources+=1
            else:
                report.failed_sources+=1
            report.total_characters+=result.characters
            report.total_chunks+=result.chunks
            report.total_embeddings+=result.embeddings
            report.total_upserted_points+=result.upserted_points
        report.points_after=self.vector_store.count_points()
        report.completed_at=datetime.now(timezone.utc).isoformat()
        report.total_latency=perf_counter()-start_time
        logger.info("Ingestion completed | Successful: %d | Failed: %d | Chunks: %d | Collection points: %d | Latency: %.3fs",report.successful_sources,report.failed_sources,report.total_chunks,report.points_after,report.total_latency)
        return report
