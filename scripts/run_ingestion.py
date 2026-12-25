import argparse
import json
import os
import logging
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from app.core.config import get_settings
from app.ingestion.sources import get_sources
from app.ingestion.web_loader import WebLoader
from app.ingestion.chunker import DocumentChunker
from app.embeddings.embedder import LocalEmbedder
from app.embeddings.document_embedder import DocumentEmbedder
from app.vector_store.qdrant_store import QdrantVectorStore
from app.ingestion.pipeline import IngestionPipeline
def parse_arguments():
    parser=argparse.ArgumentParser(description="Technical documentation ingestion pipeline")
    parser.add_argument("--framework",choices=["all","python","fastapi"],default="all")
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument("--collection",default="technical_documentation_v2")
    args=parser.parse_args()
    if args.limit is not None and args.limit<=0:
        parser.error("--limit must be greater than zero")
    if not args.collection.strip():
        parser.error("Collection name cannot be empty")
    if args.collection=="technical_documentation":
        parser.error("Original baseline collection is protected")
    return args
def save_report(report)->Path:
    report_directory=Path("data/processed/reports")
    report_directory.mkdir(parents=True,exist_ok=True)
    timestamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    report_path=report_directory/f"ingestion_report_{timestamp}.json"
    temporary_path=report_path.with_suffix(".tmp")
    with temporary_path.open("w",encoding="utf-8") as file:
        json.dump(asdict(report),file,indent=4,ensure_ascii=False)
    temporary_path.replace(report_path)
    return report_path
def print_report(report):
    print("="*75)
    print("INGESTION SUMMARY")
    print("="*75)
    print(f"Collection: {report.collection_name}")
    print(f"Total sources: {report.total_sources}")
    print(f"Successful sources: {report.successful_sources}")
    print(f"Failed sources: {report.failed_sources}")
    print(f"Total characters: {report.total_characters}")
    print(f"Total chunks generated: {report.total_chunks}")
    print(f"Total embeddings generated: {report.total_embeddings}")
    print(f"Total acknowledged upserts: {report.total_upserted_points}")
    print(f"Collection points before: {report.points_before}")
    print(f"Collection points after: {report.points_after}")
    print(f"Net new collection points: {report.points_after-report.points_before}")
    print(f"Total ingestion latency: {report.total_latency:.3f}s")
    success_rate=report.successful_sources/report.total_sources*100
    print(f"Success rate: {success_rate:.2f}%")
    print("="*75)
    print("LATENCY BREAKDOWN")
    print("="*75)
    fetch_latency=sum(result.fetch_latency for result in report.results)
    chunking_latency=sum(result.chunking_latency for result in report.results)
    embedding_latency=sum(result.embedding_latency for result in report.results)
    upsert_latency=sum(result.upsert_latency for result in report.results)
    print(f"Total fetching latency: {fetch_latency:.3f}s")
    print(f"Total chunking latency: {chunking_latency:.3f}s")
    print(f"Total embedding latency: {embedding_latency:.3f}s")
    print(f"Total upsert latency: {upsert_latency:.3f}s")
    print("="*75)
    print("SOURCE-WISE RESULTS")
    print("="*75)
    for index,result in enumerate(report.results,start=1):
        print(f"{index}. {result.framework.upper()} | {result.topic}")
        print(f"   Status: {result.status.upper()}")
        print(f"   Chunks: {result.chunks}")
        print(f"   Upserted points: {result.upserted_points}")
        print(f"   Latency: {result.total_latency:.3f}s")
        if result.error:
            print(f"   Error: {result.error}")
    print("="*75)
def main():
    args=parse_arguments()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    os.environ["QDRANT_COLLECTION_NAME"]=args.collection
    get_settings.cache_clear()
    settings=get_settings()
    framework=None if args.framework=="all" else args.framework
    sources=get_sources(framework)
    if args.limit is not None:
        sources=sources[:args.limit]
    print("="*75)
    print("TECHNICAL DOCUMENTATION INGESTION")
    print("="*75)
    print(f"Framework: {args.framework}")
    print(f"Selected sources: {len(sources)}")
    print(f"Target collection: {settings.QDRANT_COLLECTION_NAME}")
    print(f"Embedding model: {settings.EMBEDDING_MODEL}")
    print(f"Embedding dimensions: {settings.EMBEDDING_DIMENSIONS}")
    print(f"Chunk size: {settings.CHUNK_SIZE_TOKENS} tokens")
    print(f"Chunk overlap: {settings.CHUNK_OVERLAP_TOKENS} tokens")
    print(f"Qdrant mode: {settings.QDRANT_MODE}")
    vector_store=QdrantVectorStore()
    try:
        vector_store.ensure_collection()
        embedder=LocalEmbedder()
        chunker=DocumentChunker(
            chunk_size=settings.CHUNK_SIZE_TOKENS,
            chunk_overlap=settings.CHUNK_OVERLAP_TOKENS,
            length_function=embedder.count_tokens,
            length_unit="tokens"
        )
        document_embedder=DocumentEmbedder(embedder)
        with WebLoader() as loader:
            pipeline=IngestionPipeline(
                loader=loader,
                chunker=chunker,
                document_embedder=document_embedder,
                vector_store=vector_store
            )
            report=pipeline.run(sources)
        report_path=save_report(report)
        print_report(report)
        print(f"Ingestion report saved to: {report_path}")
        if report.failed_sources>0:
            print("Ingestion completed with source failures. Review the report.")
            return 1
        print("All selected sources ingested successfully.")
        return 0
    finally:
        try:
            vector_store.close()
        finally:
            get_settings.cache_clear()
if __name__=="__main__":
    raise SystemExit(main())
