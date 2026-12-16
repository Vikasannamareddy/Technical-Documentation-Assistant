from time import perf_counter
from app.core.config import get_settings
from app.core.logging import get_logger
from app.retrieval.bm25_document import BM25Document
from app.vector_store.qdrant_store import QdrantVectorStore
logger=get_logger(__name__)
class QdrantCorpusLoader:
    def __init__(self,vector_store:QdrantVectorStore,batch_size:int|None=None):
        settings=get_settings()
        self.vector_store=vector_store
        self.batch_size=batch_size if batch_size is not None else settings.BM25_SCROLL_BATCH_SIZE
        if type(self.batch_size) is not int or self.batch_size<=0:
            raise ValueError("Batch size must be a positive integer")
        self.last_load_latency=0.0
        self.last_batch_count=0
    def _convert_point(self,point)->BM25Document:
        payload=point.payload
        if not isinstance(payload,dict):
            raise ValueError(f"Missing payload for point: {point.id}")
        point_id=str(point.id)
        chunk_id=payload.get("chunk_id")
        if not isinstance(chunk_id,str) or not chunk_id.strip():
            raise ValueError(f"Missing chunk ID for point: {point_id}")
        if chunk_id!=point_id:
            raise ValueError(f"Chunk ID mismatch for point: {point_id}")
        page_content=payload.get("page_content")
        if not isinstance(page_content,str) or not page_content.strip():
            raise ValueError(f"Missing page content for chunk: {chunk_id}")
        metadata={
            key:value
            for key,value in payload.items()
            if key not in {"chunk_id","page_content"}
        }
        return BM25Document(
            chunk_id=chunk_id,
            page_content=page_content,
            metadata=metadata
        )
    def load_documents(self)->list[BM25Document]:
        start_time=perf_counter()
        self.last_load_latency=0.0
        self.last_batch_count=0
        self.vector_store.validate_collection()
        expected_count=self.vector_store.count_points()
        if expected_count<=0:
            raise ValueError("Cannot load an empty Qdrant collection")
        documents=[]
        seen_ids=set()
        seen_offsets=set()
        offset=None
        batch_count=0
        logger.info(
            f"Loading BM25 corpus from collection: "
            f"{self.vector_store.collection_name}"
        )
        while True:
            points,next_offset=self.vector_store.client.scroll(
                collection_name=self.vector_store.collection_name,
                limit=self.batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            batch_count+=1
            for point in points:
                document=self._convert_point(point)
                if document.chunk_id in seen_ids:
                    raise ValueError(
                        f"Duplicate chunk ID during corpus loading: "
                        f"{document.chunk_id}"
                    )
                documents.append(document)
                seen_ids.add(document.chunk_id)
            logger.debug(
                f"Loaded batch {batch_count}: "
                f"{len(points)} documents | "
                f"Total: {len(documents)}"
            )
            if next_offset is None:
                break
            if next_offset in seen_offsets:
                raise RuntimeError("Repeated Qdrant scroll offset detected")
            seen_offsets.add(next_offset)
            offset=next_offset
        final_count=self.vector_store.count_points()
        if len(documents)!=expected_count or final_count!=expected_count:
            raise RuntimeError(
                f"Corpus count mismatch: expected={expected_count}, "
                f"loaded={len(documents)}, current={final_count}"
            )
        documents.sort(key=lambda document:document.chunk_id)
        self.last_load_latency=perf_counter()-start_time
        self.last_batch_count=batch_count
        logger.info(
            f"Corpus loading completed: {len(documents)} documents "
            f"in {self.last_load_latency:.4f} seconds"
        )
        return documents
