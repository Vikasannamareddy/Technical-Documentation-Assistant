from dataclasses import dataclass,field
@dataclass
class SourceIngestionResult:
    source:str
    framework:str
    topic:str
    status:str
    characters:int=0
    chunks:int=0
    embeddings:int=0
    upserted_points:int=0
    fetch_latency:float=0.0
    chunking_latency:float=0.0
    embedding_latency:float=0.0
    upsert_latency:float=0.0
    total_latency:float=0.0
    error:str|None=None
@dataclass
class IngestionReport:
    collection_name:str
    started_at:str
    completed_at:str=""
    total_sources:int=0
    successful_sources:int=0
    failed_sources:int=0
    total_characters:int=0
    total_chunks:int=0
    total_embeddings:int=0
    total_upserted_points:int=0
    points_before:int=0
    points_after:int=0
    total_latency:float=0.0
    results:list[SourceIngestionResult]=field(default_factory=list)
