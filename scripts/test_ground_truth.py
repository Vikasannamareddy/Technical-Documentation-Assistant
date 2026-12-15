
from tempfile import TemporaryDirectory
from pathlib import Path
from app.evaluation.ground_truth import RelevanceJudgment,QueryGroundTruth
from app.evaluation.annotation_store import AnnotationStore
def main():
    judgments=[
        RelevanceJudgment("PY01","chunk-1",3,"python-docs","Direct answer"),
        RelevanceJudgment("PY01","chunk-2",2,"python-docs","Useful evidence"),
        RelevanceJudgment("PY01","chunk-3",1,"python-docs","Partial information"),
        RelevanceJudgment("PY01","chunk-4",0,"python-docs","Irrelevant")
    ]
    query=QueryGroundTruth(
        query_id="PY01",
        query="How do you define a function in Python?",
        answerable=True,
        judgments=judgments
    )
    print("="*70)
    print("GROUND TRUTH VALIDATION")
    print("="*70)
    print(f"Query: {query.query}")
    print(f"Total judgments: {len(query.judgments)}")
    for judgment in query.judgments:
        print(f"{judgment.chunk_id} | Grade: {judgment.relevance} | Relevant: {judgment.is_relevant}")
    print(f"Relevant chunk IDs: {sorted(query.get_relevant_chunk_ids())}")
    print(f"Relevance map: {query.get_relevance_map()}")
    assert query.get_relevance("chunk-1")==3
    assert query.get_relevance("chunk-4")==0
    assert query.get_relevance("unknown-chunk") is None
    assert query.get_relevant_chunk_ids()=={"chunk-1","chunk-2"}
    with TemporaryDirectory() as directory:
        path=Path(directory)/"ground_truth.json"
        store=AnnotationStore(str(path))
        assert store.load()==[]
        store.save([query])
        loaded=store.load()
        assert len(loaded)==1
        assert loaded[0].get_relevance_map()==query.get_relevance_map()
        print("JSON persistence: PASSED")
        query.add_judgment(
            RelevanceJudgment("PY01","chunk-3",2,"python-docs","Updated judgment")
        )
        store.upsert_query(query)
        updated=store.get_query("PY01")
        assert updated.get_relevance("chunk-3")==2
        assert len(updated.judgments)==4
        print("Annotation update: PASSED")
        assert store.get_query("unknown") is None
        print("Unknown query handling: PASSED")
    print("="*70)
    print("All ground truth validations passed successfully.")
if __name__=="__main__":
    main()
