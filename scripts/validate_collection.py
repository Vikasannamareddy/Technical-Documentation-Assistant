
import argparse
import logging
import math
import os
from collections import Counter,defaultdict
from statistics import mean
from time import perf_counter
from app.core.config import get_settings
from app.ingestion.sources import get_sources
from app.vector_store.qdrant_store import QdrantVectorStore
def parse_arguments():
    parser=argparse.ArgumentParser(description="Validate Qdrant documentation collection")
    parser.add_argument("--collection",default="technical_documentation_v2")
    return parser.parse_args()
def validate_collection(vector_store,settings):
    start_time=perf_counter()
    vector_store.validate_collection()
    expected_sources={source.url:source for source in get_sources()}
    required_metadata={
        "source",
        "title",
        "framework",
        "topic",
        "version",
        "chunk_id",
        "chunk_index",
        "total_chunks",
        "token_count",
        "page_content",
        "embedding_model",
        "embedding_dimensions"
    }
    source_counts=Counter()
    framework_counts=Counter()
    topic_counts=Counter()
    content_counts=Counter()
    source_indexes=defaultdict(list)
    source_total_chunks=defaultdict(set)
    token_counts=[]
    errors=[]
    total_points=0
    offset=None
    print("="*75)
    print("QDRANT COLLECTION VALIDATION")
    print("="*75)
    print(f"Collection: {vector_store.collection_name}")
    print(f"Expected sources: {len(expected_sources)}")
    print(f"Expected dimensions: {settings.EMBEDDING_DIMENSIONS}")
    while True:
        points,next_offset=vector_store.client.scroll(
            collection_name=vector_store.collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=True
        )
        for point in points:
            total_points+=1
            point_id=str(point.id)
            payload=point.payload or {}
            vector=point.vector
            missing_fields=required_metadata-set(payload)
            if missing_fields:
                errors.append(f"{point_id}: Missing metadata {sorted(missing_fields)}")
            source=payload.get("source")
            framework=payload.get("framework")
            topic=payload.get("topic")
            content=payload.get("page_content")
            token_count=payload.get("token_count")
            chunk_index=payload.get("chunk_index")
            declared_total=payload.get("total_chunks")
            if payload.get("chunk_id")!=point_id:
                errors.append(f"{point_id}: Chunk ID mismatch")
            if isinstance(source,str) and source:
                source_counts[source]+=1
                expected_source=expected_sources.get(source)
                if expected_source is None:
                    errors.append(f"{point_id}: Unexpected source {source}")
                else:
                    if framework!=expected_source.framework:
                        errors.append(f"{point_id}: Framework mismatch")
                    if topic!=expected_source.topic:
                        errors.append(f"{point_id}: Topic mismatch")
                    if payload.get("version")!=expected_source.version:
                        errors.append(f"{point_id}: Version mismatch")
                if type(chunk_index) is int and chunk_index>=0:
                    source_indexes[source].append(chunk_index)
                else:
                    errors.append(f"{point_id}: Invalid chunk index")
                if type(declared_total) is int and declared_total>0:
                    source_total_chunks[source].add(declared_total)
                else:
                    errors.append(f"{point_id}: Invalid total chunks")
            else:
                errors.append(f"{point_id}: Invalid source")
            if isinstance(framework,str):
                framework_counts[framework]+=1
            if isinstance(topic,str):
                topic_counts[topic]+=1
            if not isinstance(content,str) or not content.strip():
                errors.append(f"{point_id}: Empty or invalid content")
            elif isinstance(source,str):
                content_counts[(source,content)]+=1
            if type(token_count) is not int or token_count<=0:
                errors.append(f"{point_id}: Invalid token count")
            else:
                token_counts.append(token_count)
                if token_count>settings.CHUNK_SIZE_TOKENS:
                    errors.append(f"{point_id}: Chunk exceeds configured token limit")
            if payload.get("embedding_model")!=settings.EMBEDDING_MODEL:
                errors.append(f"{point_id}: Embedding model mismatch")
            if payload.get("embedding_dimensions")!=settings.EMBEDDING_DIMENSIONS:
                errors.append(f"{point_id}: Embedding metadata dimension mismatch")
            if not isinstance(vector,list):
                errors.append(f"{point_id}: Invalid vector format")
            elif len(vector)!=settings.EMBEDDING_DIMENSIONS:
                errors.append(f"{point_id}: Invalid vector dimensions")
            elif not all(isinstance(value,(int,float)) and math.isfinite(value) for value in vector):
                errors.append(f"{point_id}: Non-finite vector values")
            elif not any(vector):
                errors.append(f"{point_id}: Zero vector")
            else:
                norm=math.sqrt(sum(value*value for value in vector))
                if not math.isclose(norm,1.0,rel_tol=1e-4,abs_tol=1e-4):
                    errors.append(f"{point_id}: Vector is not normalized")
        print(f"Validated points: {total_points}")
        if next_offset is None:
            break
        offset=next_offset
    missing_sources=set(expected_sources)-set(source_counts)
    duplicate_chunks=sum(count-1 for count in content_counts.values() if count>1)
    for source in sorted(missing_sources):
        errors.append(f"Missing documentation source: {source}")
    for source,count in source_counts.items():
        indexes=source_indexes[source]
        declared_totals=source_total_chunks[source]
        if len(indexes)!=len(set(indexes)):
            errors.append(f"Duplicate chunk indexes: {source}")
        if sorted(indexes)!=list(range(count)):
            errors.append(f"Missing or inconsistent chunk indexes: {source}")
        if declared_totals!={count}:
            errors.append(f"Inconsistent total chunk metadata: {source}")
    database_count=vector_store.count_points()
    if database_count!=total_points:
        errors.append(f"Point count mismatch: database={database_count},scanned={total_points}")
    if total_points==0:
        errors.append("Collection is empty")
    print("="*75)
    print("COLLECTION SUMMARY")
    print("="*75)
    print(f"Database point count: {database_count}")
    print(f"Scanned points: {total_points}")
    print(f"Unique documentation sources: {len(source_counts)}")
    print(f"Missing sources: {len(missing_sources)}")
    print(f"Repeated chunk content: {duplicate_chunks}")
    print(f"Validation errors: {len(errors)}")
    print("="*75)
    print("FRAMEWORK DISTRIBUTION")
    print("="*75)
    for framework,count in sorted(framework_counts.items()):
        unique_sources=sum(1 for source in source_counts if source in expected_sources and expected_sources[source].framework==framework)
        percentage=count/total_points*100 if total_points else 0
        print(f"{framework.upper()}: {unique_sources} sources | {count} chunks | {percentage:.2f}%")
    print("="*75)
    print("TOPIC DISTRIBUTION")
    print("="*75)
    for topic,count in topic_counts.most_common():
        print(f"{topic}: {count} chunks")
    print("="*75)
    print("TOKEN STATISTICS")
    print("="*75)
    if token_counts:
        print(f"Minimum tokens: {min(token_counts)}")
        print(f"Maximum tokens: {max(token_counts)}")
        print(f"Average tokens: {mean(token_counts):.2f}")
        print(f"Total content tokens: {sum(token_counts)}")
    print("="*75)
    print("SOURCE-WISE CHUNK COUNTS")
    print("="*75)
    for source,count in source_counts.most_common():
        print(f"{count} chunks | {source}")
    print("="*75)
    print("VALIDATION RESULT")
    print("="*75)
    if duplicate_chunks:
        print(f"WARNING: Found {duplicate_chunks} repeated chunks within sources")
        print("Review repeated content before deciding whether to remove it")
    if errors:
        for error in errors[:30]:
            print(f"ERROR: {error}")
        if len(errors)>30:
            print(f"Additional errors: {len(errors)-30}")
        print("Collection validation: FAILED")
    else:
        print("Collection validation: PASSED")
    print(f"Validation latency: {perf_counter()-start_time:.3f}s")
    return not errors
def main():
    args=parse_arguments()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    os.environ["QDRANT_COLLECTION_NAME"]=args.collection
    get_settings.cache_clear()
    settings=get_settings()
    vector_store=QdrantVectorStore()
    try:
        success=validate_collection(vector_store,settings)
        return 0 if success else 1
    finally:
        vector_store.close()
        get_settings.cache_clear()
if __name__=="__main__":
    raise SystemExit(main())
