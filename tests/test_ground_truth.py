
import pytest
from app.evaluation.ground_truth import RelevanceGrade,RelevanceJudgment,QueryGroundTruth
@pytest.fixture
def judgments():
    return [
        RelevanceJudgment("PY01","chunk_1",3,"source_1"),
        RelevanceJudgment("PY01","chunk_2",2,"source_2"),
        RelevanceJudgment("PY01","chunk_3",1,"source_3"),
        RelevanceJudgment("PY01","chunk_4",0,"source_4")
    ]
@pytest.fixture
def ground_truth(judgments):
    return QueryGroundTruth(
        query_id="PY01",
        query="How do you define a function in Python?",
        answerable=True,
        judgments=judgments
    )
def test_relevance_grade_values():
    assert RelevanceGrade.IRRELEVANT==0
    assert RelevanceGrade.PARTIALLY_RELEVANT==1
    assert RelevanceGrade.RELEVANT==2
    assert RelevanceGrade.HIGHLY_RELEVANT==3
@pytest.mark.parametrize("grade,expected",[(0,False),(1,False),(2,True),(3,True)])
def test_binary_relevance(grade,expected):
    judgment=RelevanceJudgment("PY01","chunk_1",grade,"source")
    assert judgment.is_relevant==expected
@pytest.mark.parametrize("grade",[-1,4,1.5,"3",True,None])
def test_invalid_relevance_grade(grade):
    with pytest.raises(ValueError):
        RelevanceJudgment("PY01","chunk_1",grade,"source")
def test_empty_query_id():
    with pytest.raises(ValueError):
        RelevanceJudgment("","chunk_1",3,"source")
def test_empty_chunk_id():
    with pytest.raises(ValueError):
        RelevanceJudgment("PY01","",3,"source")
def test_get_relevance(ground_truth):
    assert ground_truth.get_relevance("chunk_1")==3
    assert ground_truth.get_relevance("chunk_4")==0
def test_unknown_chunk(ground_truth):
    assert ground_truth.get_relevance("unknown") is None
def test_get_relevant_ids(ground_truth):
    assert ground_truth.get_relevant_chunk_ids()=={"chunk_1","chunk_2"}
def test_custom_relevance_threshold(ground_truth):
    assert ground_truth.get_relevant_chunk_ids(3)=={"chunk_1"}
def test_relevance_map(ground_truth):
    assert ground_truth.get_relevance_map()=={
        "chunk_1":3,
        "chunk_2":2,
        "chunk_3":1,
        "chunk_4":0
    }
def test_add_new_judgment(ground_truth):
    judgment=RelevanceJudgment("PY01","chunk_5",3,"source_5")
    ground_truth.add_judgment(judgment)
    assert len(ground_truth.judgments)==5
    assert ground_truth.get_relevance("chunk_5")==3
def test_update_existing_judgment(ground_truth):
    judgment=RelevanceJudgment("PY01","chunk_1",1,"source_1")
    ground_truth.add_judgment(judgment)
    assert len(ground_truth.judgments)==4
    assert ground_truth.get_relevance("chunk_1")==1
def test_mismatched_query_id(ground_truth):
    judgment=RelevanceJudgment("PY02","chunk_5",3,"source")
    with pytest.raises(ValueError):
        ground_truth.add_judgment(judgment)
def test_duplicate_judgments(judgments):
    with pytest.raises(ValueError):
        QueryGroundTruth(
            query_id="PY01",
            query="Example question",
            answerable=True,
            judgments=[judgments[0],judgments[0]]
        )
def test_empty_query():
    with pytest.raises(ValueError):
        QueryGroundTruth("PY01","",True)
def test_empty_ground_truth():
    ground_truth=QueryGroundTruth("PY01","Example question",True)
    assert ground_truth.get_relevance_map()=={}
    assert ground_truth.get_relevant_chunk_ids()==set()
@pytest.mark.parametrize("threshold",[0,-1,4])
def test_invalid_relevance_threshold(ground_truth,threshold):
    with pytest.raises(ValueError):
        ground_truth.get_relevant_chunk_ids(threshold)
