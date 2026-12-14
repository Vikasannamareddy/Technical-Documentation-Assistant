
import logging
import math
from pathlib import Path
from time import perf_counter
from uuid import UUID
from qdrant_client import QdrantClient,models
from app.core.config import get_settings
from app.embeddings.embedded_document import EmbeddedDocument
from app.retrieval.retrieved_document import RetrievedDocument
logger=logging.getLogger(__name__)
class VectorStoreError(Exception):
    """Raised when a vector database operation fails."""
class QdrantVectorStore:
    # INITIALIZATION
    def __init__(self,client:QdrantClient|None=None):
        settings=get_settings()
        self.mode=settings.QDRANT_MODE
        self.collection_name=settings.QDRANT_COLLECTION_NAME
        self.dimensions=settings.EMBEDDING_DIMENSIONS
        self.embedding_model=settings.EMBEDDING_MODEL
        self.batch_size=settings.QDRANT_BATCH_SIZE
        start_time=perf_counter()
        try:
            if client is not None:
                self.client=client
            elif self.mode=="local":
                storage_path=Path(settings.QDRANT_PATH)
                storage_path.mkdir(parents=True,exist_ok=True)
                self.client=QdrantClient(path=str(storage_path))
            else:
                api_key=settings.QDRANT_API_KEY.get_secret_value() if settings.QDRANT_API_KEY else None
                self.client=QdrantClient(url=settings.QDRANT_URL,api_key=api_key or None,timeout=settings.QDRANT_TIMEOUT)
            self.client.get_collections()
        except Exception as exc:
            logger.error("Qdrant initialization failed: %s",type(exc).__name__)
            raise VectorStoreError("Failed to initialize Qdrant vector store") from exc
        logger.info("Qdrant initialized | Mode: %s | Collection: %s | Dimensions: %d | Latency: %.3f seconds",self.mode,self.collection_name,self.dimensions,perf_counter()-start_time)
    # HEALTH CHECK
    def health_check(self)->bool:
        """Check whether the Qdrant database is accessible."""
        try:
            self.client.get_collections()
            return True
        except Exception as exc:
            logger.error("Qdrant health check failed: %s",type(exc).__name__)
            return False
    # COLLECTION MANAGEMENT
    def ensure_collection(self)->None:
        """Create the collection if it does not exist and validate it."""
        try:
            exists=self.client.collection_exists(collection_name=self.collection_name)
            if not exists:
                self.client.create_collection(collection_name=self.collection_name,vectors_config=models.VectorParams(size=self.dimensions,distance=models.Distance.COSINE))
                logger.info("Collection created: %s",self.collection_name)
            else:
                logger.info("Collection already exists: %s",self.collection_name)
            self.validate_collection()
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.error("Collection initialization failed: %s",type(exc).__name__)
            raise VectorStoreError("Failed to initialize collection") from exc
    def validate_collection(self)->None:
        """Validate vector dimensions, distance metric and embedding model."""
        try:
            collection=self.client.get_collection(collection_name=self.collection_name)
            vector_config=collection.config.params.vectors
            if not isinstance(vector_config,models.VectorParams):
                raise VectorStoreError("Unsupported collection vector configuration")
            if vector_config.size!=self.dimensions:
                raise VectorStoreError(f"Collection dimension mismatch. Expected {self.dimensions}, found {vector_config.size}")
            if vector_config.distance!=models.Distance.COSINE:
                raise VectorStoreError(f"Collection distance mismatch. Expected COSINE, found {vector_config.distance}")
            incompatible_points,_=self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(must_not=[models.FieldCondition(key="embedding_model",match=models.MatchValue(value=self.embedding_model))]),
                limit=1,
                with_payload=True,
                with_vectors=False
            )
            if incompatible_points:
                raise VectorStoreError("Collection contains points from an incompatible or unknown embedding model")
            logger.info("Collection validation successful | Dimensions: %d | Distance: %s",vector_config.size,vector_config.distance)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Failed to validate collection") from exc
    # POINT CONVERSION
    def _build_point(self,document:EmbeddedDocument)->models.PointStruct:
        """Convert an embedded document into a validated Qdrant point."""
        try:
            point_id=str(UUID(document.chunk_id))
        except (ValueError,TypeError,AttributeError) as exc:
            raise ValueError(f"Invalid chunk UUID: {document.chunk_id}") from exc
        if not document.page_content.strip():
            raise ValueError("Document content cannot be empty")
        if len(document.embedding)!=self.dimensions:
            raise ValueError(f"Invalid embedding dimensions for chunk {document.chunk_id}")
        if not all(math.isfinite(value) for value in document.embedding):
            raise ValueError(f"Embedding contains invalid values: {document.chunk_id}")
        if not any(document.embedding):
            raise ValueError("Zero vectors are not supported")
        if document.metadata.get("embedding_model")!=self.embedding_model:
            raise ValueError("Document embedding model mismatch")
        payload={
            **document.metadata,
            "chunk_id":point_id,
            "page_content":document.page_content,
            "embedding_model":self.embedding_model,
            "embedding_dimensions":self.dimensions
        }
        return models.PointStruct(id=point_id,vector=document.embedding,payload=payload)
    # VECTOR UPSERT
    def upsert_documents(self,documents:list[EmbeddedDocument])->int:
        """Validate and insert or update embedded documents in batches."""
        if not documents:
            logger.warning("No embedded documents provided")
            return 0
        start_time=perf_counter()
        points=[self._build_point(document) for document in documents]
        point_ids=[point.id for point in points]
        if len(point_ids)!=len(set(point_ids)):
            raise ValueError("Duplicate chunk IDs in upsert input")
        self.ensure_collection()
        total_upserted=0
        try:
            for start in range(0,len(points),self.batch_size):
                batch=points[start:start+self.batch_size]
                self.client.upsert(collection_name=self.collection_name,points=batch,wait=True)
                total_upserted+=len(batch)
                logger.info("Upserted batch | Batch size: %d | Total processed: %d",len(batch),total_upserted)
        except Exception as exc:
            logger.error("Vector upsert failed after %d acknowledged points: %s",total_upserted,type(exc).__name__)
            raise VectorStoreError(f"Vector upsert failed after {total_upserted} acknowledged points") from exc
        logger.info("Vector upsert completed | Points: %d | Latency: %.3f seconds",total_upserted,perf_counter()-start_time)
        return total_upserted
    # POINT COUNT
    def count_points(self)->int:
        """Return the exact number of points in the collection."""
        try:
            result=self.client.count(collection_name=self.collection_name,exact=True)
            return result.count
        except Exception as exc:
            raise VectorStoreError("Failed to count collection points") from exc
    # SEMANTIC SEARCH
    def search(self,query_vector:list[float],top_k:int=5,score_threshold:float|None=None,source:str|None=None)->list[RetrievedDocument]:
        """Retrieve relevant documents using cosine similarity."""
        if top_k<=0:
            raise ValueError("top_k must be greater than zero")
        if len(query_vector)!=self.dimensions:
            raise ValueError(f"Query vector must contain {self.dimensions} dimensions")
        if not all(math.isfinite(value) for value in query_vector):
            raise ValueError("Query vector contains invalid values")
        if not any(query_vector):
            raise ValueError("Query vector cannot be a zero vector")
        if score_threshold is not None:
            if not -1.0<=score_threshold<=1.0:
                raise ValueError("Score threshold must be between -1 and 1")
        start_time=perf_counter()
        query_filter=None
        if source is not None:
            if not source.strip():
                raise ValueError("Source filter cannot be empty")
            query_filter=models.Filter(must=[models.FieldCondition(key="source",match=models.MatchValue(value=source))])
        try:
            response=self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False
            )
            results=[]
            for point in response.points:
                payload=dict(point.payload or {})
                page_content=payload.pop("page_content","")
                if not isinstance(page_content,str) or not page_content.strip():
                    logger.warning("Skipping point with missing content: %s",point.id)
                    continue
                document=RetrievedDocument(chunk_id=str(point.id),page_content=page_content,score=float(point.score),metadata=payload)
                results.append(document)
            logger.info("Vector search completed | Requested: %d | Retrieved: %d | Latency: %.3f seconds",top_k,len(results),perf_counter()-start_time)
            return results
        except Exception as exc:
            logger.error("Vector search failed: %s",type(exc).__name__)
            raise VectorStoreError("Failed to retrieve similar documents") from exc
    # CONNECTION CLEANUP
    def close(self)->None:
        """Close the Qdrant client connection."""
        self.client.close()
        logger.info("Qdrant connection closed")
