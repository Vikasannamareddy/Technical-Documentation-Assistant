
import json
import pytest
from app.evaluation.annotation_store import AnnotationStore
from app.evaluation.ground_truth import QueryGroundTruth,RelevanceJudgment
@pytest.fixture
def annotation_path(tmp_path):
    return tmp_path/"ground_truth.json"
@pytest.fixture
def store(annotation_path):
    return AnnotationStore(
        path=str(annotation_path),
        collection_name="test_collection",
        collection_fingerprint="test_fingerprint"
    )
@pytest.fixture
def ground_truth():
    return QueryGroundTruth(
        query_id="PY01",
        query="How do Python functions work?",
        answerable=True,
        judgments=[
            RelevanceJudgment("PY01","chunk_1",3,"source_1"),
            RelevanceJudgment("PY01","chunk_2",0,"source_2")
        ]
    )
def test_missing_file(store):
    assert store.load()==[]
def test_empty_file(store,annotation_path):
    annotation_path.write_text("",encoding="utf-8")
    assert store.load()==[]
def test_whitespace_file(store,annotation_path):
    annotation_path.write_text(" \n\t ",encoding="utf-8")
    assert store.load()==[]
def test_save_and_load(store,ground_truth):
    store.save([ground_truth])
    loaded=store.load()
    assert len(loaded)==1
    assert loaded[0]==ground_truth
def test_file_creation(store,ground_truth,annotation_path):
    store.save([ground_truth])
    assert annotation_path.exists()
def test_json_metadata(store,ground_truth,annotation_path):
    store.save([ground_truth])
    payload=json.loads(annotation_path.read_text(encoding="utf-8"))
    assert payload["schema_version"]==1
    assert payload["collection_name"]=="test_collection"
    assert payload["collection_fingerprint"]=="test_fingerprint"
    assert "updated_at" in payload
def test_get_existing_query(store,ground_truth):
    store.save([ground_truth])
    assert store.get_query("PY01")==ground_truth
def test_get_unknown_query(store,ground_truth):
    store.save([ground_truth])
    assert store.get_query("UNKNOWN") is None
def test_upsert_new_query(store,ground_truth):
    store.upsert_query(ground_truth)
    assert len(store.load())==1
def test_upsert_existing_query(store,ground_truth):
    store.save([ground_truth])
    ground_truth.add_judgment(
        RelevanceJudgment("PY01","chunk_1",2,"source_1")
    )
    store.upsert_query(ground_truth)
    loaded=store.load()
    assert len(loaded)==1
    assert loaded[0].get_relevance("chunk_1")==2
def test_multiple_queries(store,ground_truth):
    second=QueryGroundTruth("PY02","How do loops work?",True)
    store.save([ground_truth,second])
    assert len(store.load())==2
def test_duplicate_query_ids(store,ground_truth):
    with pytest.raises(ValueError):
        store.save([ground_truth,ground_truth])
def test_invalid_json(store,annotation_path):
    annotation_path.write_text("{invalid json",encoding="utf-8")
    with pytest.raises(ValueError):
        store.load()
def test_invalid_json_structure(store,annotation_path):
    annotation_path.write_text("[]",encoding="utf-8")
    with pytest.raises(ValueError):
        store.load()
def test_schema_mismatch(store,ground_truth,annotation_path):
    store.save([ground_truth])
    payload=json.loads(annotation_path.read_text(encoding="utf-8"))
    payload["schema_version"]=999
    annotation_path.write_text(json.dumps(payload),encoding="utf-8")
    with pytest.raises(ValueError):
        store.load()
def test_collection_mismatch(store,ground_truth,annotation_path):
    store.save([ground_truth])
    incompatible_store=AnnotationStore(
        path=str(annotation_path),
        collection_name="another_collection"
    )
    with pytest.raises(ValueError):
        incompatible_store.load()
def test_fingerprint_mismatch(store,ground_truth,annotation_path):
    store.save([ground_truth])
    incompatible_store=AnnotationStore(
        path=str(annotation_path),
        collection_name="test_collection",
        collection_fingerprint="different_fingerprint"
    )
    with pytest.raises(ValueError):
        incompatible_store.load()
def test_empty_annotations(store):
    store.save([])
    assert store.load()==[]
def test_corrupted_file_preserved(store,annotation_path):
    original_content="{corrupted annotation data"
    annotation_path.write_text(original_content,encoding="utf-8")
    with pytest.raises(ValueError):
        store.load()
    assert annotation_path.read_text(encoding="utf-8")==original_content
