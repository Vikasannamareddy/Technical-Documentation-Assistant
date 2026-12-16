from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from app.retrieval.corpus_loader import QdrantCorpusLoader
from app.retrieval.bm25_document import BM25Document
def create_point(chunk_id,content="Python functions",metadata=None):
    payload={
        "chunk_id":chunk_id,
        "page_content":content,
        "framework":"python",
        "topic":"functions",
        "source":"python-docs"
    }
    if metadata:
        payload.update(metadata)
    return SimpleNamespace(id=chunk_id,payload=payload)
@pytest.fixture
def vector_store():
    store=MagicMock()
    store.collection_name="technical_documentation_v2"
    store.count_points.return_value=2
    store.client.scroll.return_value=(
        [
            create_point("D1"),
            create_point("D2","Python classes")
        ],
        None
    )
    return store
@pytest.fixture
def loader(vector_store):
    return QdrantCorpusLoader(vector_store,batch_size=100)
def test_loader_initialization(loader):
    assert loader.batch_size==100
    assert loader.last_load_latency==0
    assert loader.last_batch_count==0
@pytest.mark.parametrize("batch_size",[0,-1,1.5,True])
def test_invalid_batch_size(vector_store,batch_size):
    with pytest.raises(ValueError):
        QdrantCorpusLoader(vector_store,batch_size=batch_size)
def test_default_batch_size(vector_store):
    loader=QdrantCorpusLoader(vector_store)
    assert loader.batch_size>0
def test_load_documents(loader):
    documents=loader.load_documents()
    assert len(documents)==2
    assert all(isinstance(document,BM25Document) for document in documents)
def test_collection_validation(loader,vector_store):
    loader.load_documents()
    vector_store.validate_collection.assert_called_once()
def test_scroll_without_vectors(loader,vector_store):
    loader.load_documents()
    vector_store.client.scroll.assert_called_once_with(
        collection_name="technical_documentation_v2",
        limit=100,
        offset=None,
        with_payload=True,
        with_vectors=False
    )
def test_metadata_preservation(loader):
    document=loader.load_documents()[0]
    assert document.chunk_id=="D1"
    assert document.page_content=="Python functions"
    assert document.metadata["framework"]=="python"
    assert document.metadata["topic"]=="functions"
    assert document.metadata["source"]=="python-docs"
def test_content_not_duplicated_in_metadata(loader):
    document=loader.load_documents()[0]
    assert "page_content" not in document.metadata
    assert "chunk_id" not in document.metadata
def test_additional_metadata_preserved(loader,vector_store):
    vector_store.count_points.return_value=1
    vector_store.client.scroll.return_value=(
        [create_point("D1",metadata={"version":"3.11","chunk_index":2})],
        None
    )
    document=loader.load_documents()[0]
    assert document.metadata["version"]=="3.11"
    assert document.metadata["chunk_index"]==2
def test_pagination(loader,vector_store):
    vector_store.count_points.return_value=3
    vector_store.client.scroll.side_effect=[
        ([create_point("D1"),create_point("D2")],"D3"),
        ([create_point("D3")],None)
    ]
    documents=loader.load_documents()
    assert len(documents)==3
    assert vector_store.client.scroll.call_count==2
    second_call=vector_store.client.scroll.call_args_list[1]
    assert second_call.kwargs["offset"]=="D3"
    assert loader.last_batch_count==2
def test_deterministic_document_order(loader,vector_store):
    vector_store.client.scroll.return_value=(
        [create_point("D2"),create_point("D1")],
        None
    )
    documents=loader.load_documents()
    assert [document.chunk_id for document in documents]==["D1","D2"]
def test_empty_collection(loader,vector_store):
    vector_store.count_points.return_value=0
    with pytest.raises(ValueError,match="empty Qdrant collection"):
        loader.load_documents()
    vector_store.client.scroll.assert_not_called()
def test_missing_payload(loader):
    point=SimpleNamespace(id="D1",payload=None)
    with pytest.raises(ValueError,match="Missing payload"):
        loader._convert_point(point)
@pytest.mark.parametrize("chunk_id",[None,"",123])
def test_invalid_chunk_id(loader,chunk_id):
    point=create_point("D1")
    point.payload["chunk_id"]=chunk_id
    with pytest.raises(ValueError,match="Missing chunk ID"):
        loader._convert_point(point)
def test_chunk_id_mismatch(loader):
    point=create_point("D1")
    point.payload["chunk_id"]="D2"
    with pytest.raises(ValueError,match="Chunk ID mismatch"):
        loader._convert_point(point)
@pytest.mark.parametrize("content",[None,""," ",123])
def test_invalid_content(loader,content):
    point=create_point("D1",content)
    with pytest.raises(ValueError,match="Missing page content"):
        loader._convert_point(point)
def test_duplicate_chunk_ids(loader,vector_store):
    vector_store.client.scroll.return_value=(
        [create_point("D1"),create_point("D1")],
        None
    )
    with pytest.raises(ValueError,match="Duplicate chunk ID"):
        loader.load_documents()
def test_repeated_scroll_offset(loader,vector_store):
    vector_store.client.scroll.side_effect=[
        ([create_point("D1")],"D2"),
        ([create_point("D2")],"D2")
    ]
    with pytest.raises(RuntimeError,match="Repeated Qdrant scroll offset"):
        loader.load_documents()
def test_incomplete_corpus(loader,vector_store):
    vector_store.count_points.return_value=3
    with pytest.raises(RuntimeError,match="Corpus count mismatch"):
        loader.load_documents()
def test_collection_count_changed(loader,vector_store):
    vector_store.count_points.side_effect=[2,3]
    with pytest.raises(RuntimeError,match="Corpus count mismatch"):
        loader.load_documents()
def test_scroll_failure(loader,vector_store):
    vector_store.client.scroll.side_effect=RuntimeError("Connection failed")
    with pytest.raises(RuntimeError,match="Connection failed"):
        loader.load_documents()
def test_validation_failure(loader,vector_store):
    vector_store.validate_collection.side_effect=ValueError("Invalid collection")
    with pytest.raises(ValueError,match="Invalid collection"):
        loader.load_documents()
def test_loading_statistics(loader):
    loader.load_documents()
    assert loader.last_load_latency>=0
    assert loader.last_batch_count==1
