from copy import deepcopy
import pytest
from app.retrieval.rank_fusion import RankFusion
from app.retrieval.retrieved_document import RetrievedDocument
def create_document(chunk_id="A",score=0.9,content=None,metadata=None):
    return RetrievedDocument(
        chunk_id=chunk_id,
        page_content=content if content is not None else f"Document {chunk_id}",
        score=score,
        metadata=metadata if metadata is not None else {
            "source":"technical-docs",
            "framework":"python",
            "topic":"functions"
        }
    )
@pytest.fixture
def fusion():
    return RankFusion(k=60)
@pytest.fixture
def rankings():
    return {
        "semantic":[
            create_document("A",0.92),
            create_document("B",0.87),
            create_document("C",0.79)
        ],
        "bm25":[
            create_document("B",18.5),
            create_document("D",15.2),
            create_document("A",12.1)
        ]
    }
def test_default_rrf_constant():
    assert RankFusion().k==60
def test_custom_rrf_constant():
    assert RankFusion(k=10).k==10
@pytest.mark.parametrize("k",[0,-1,1.5,True,"60",None])
def test_invalid_rrf_constant(k):
    with pytest.raises(ValueError):
        RankFusion(k=k)
def test_single_rank_contribution(fusion):
    assert fusion.calculate_contribution(1)==pytest.approx(1/61)
def test_weighted_contribution(fusion):
    assert fusion.calculate_contribution(1,0.7)==pytest.approx(0.7/61)
def test_zero_weight_contribution(fusion):
    assert fusion.calculate_contribution(1,0)==0
def test_higher_rank_has_higher_contribution(fusion):
    assert fusion.calculate_contribution(1)>fusion.calculate_contribution(10)
@pytest.mark.parametrize("rank",[0,-1,1.5,True,"1",None])
def test_invalid_rank(fusion,rank):
    with pytest.raises(ValueError):
        fusion.calculate_contribution(rank)
@pytest.mark.parametrize("weight",[-1,float("nan"),float("inf"),True,"0.5",None])
def test_invalid_contribution_weight(fusion,weight):
    with pytest.raises(ValueError):
        fusion.calculate_contribution(1,weight)
def test_standard_rrf_order(fusion,rankings):
    results=fusion.fuse(rankings)
    assert [result.chunk_id for result in results]==["B","A","D","C"]
def test_standard_rrf_scores(fusion,rankings):
    results=fusion.fuse(rankings)
    expected={
        "A":1/61+1/63,
        "B":1/62+1/61,
        "C":1/63,
        "D":1/62
    }
    for result in results:
        assert result.score==pytest.approx(expected[result.chunk_id])
def test_weighted_rrf_order(fusion,rankings):
    results=fusion.fuse(
        rankings,
        weights={"semantic":0.7,"bm25":0.3}
    )
    assert [result.chunk_id for result in results]==["A","B","C","D"]
def test_weighted_rrf_score(fusion,rankings):
    results=fusion.fuse(
        rankings,
        weights={"semantic":0.7,"bm25":0.3}
    )
    assert results[0].score==pytest.approx(0.7/61+0.3/63)
def test_equal_weight_ranking(fusion,rankings):
    standard=fusion.fuse(rankings)
    weighted=fusion.fuse(
        rankings,
        weights={"semantic":0.5,"bm25":0.5}
    )
    assert [result.chunk_id for result in standard]==[
        result.chunk_id for result in weighted
    ]
    assert weighted[0].score==pytest.approx(standard[0].score/2)
def test_deduplication(fusion,rankings):
    results=fusion.fuse(rankings)
    assert len(results)==4
    assert len({result.chunk_id for result in results})==4
def test_top_k_selection(fusion,rankings):
    results=fusion.fuse(rankings,top_k=2)
    assert [result.chunk_id for result in results]==["B","A"]
def test_top_k_larger_than_corpus(fusion,rankings):
    assert len(fusion.fuse(rankings,top_k=100))==4
@pytest.mark.parametrize("top_k",[0,-1,1.5,True,"5"])
def test_invalid_top_k(fusion,rankings,top_k):
    with pytest.raises(ValueError):
        fusion.fuse(rankings,top_k=top_k)
def test_empty_rankings(fusion):
    assert fusion.fuse({})==[]
def test_empty_result_lists(fusion):
    assert fusion.fuse({"semantic":[],"bm25":[]})==[]
def test_single_retrieval_method(fusion,rankings):
    results=fusion.fuse({"semantic":rankings["semantic"]})
    assert [result.chunk_id for result in results]==["A","B","C"]
def test_empty_semantic_results(fusion,rankings):
    results=fusion.fuse({
        "semantic":[],
        "bm25":rankings["bm25"]
    })
    assert [result.chunk_id for result in results]==["B","D","A"]
def test_empty_bm25_results(fusion,rankings):
    results=fusion.fuse({
        "semantic":rankings["semantic"],
        "bm25":[]
    })
    assert [result.chunk_id for result in results]==["A","B","C"]
def test_zero_weight_excludes_method(fusion,rankings):
    results=fusion.fuse(
        rankings,
        weights={"semantic":1.0,"bm25":0.0}
    )
    assert [result.chunk_id for result in results]==["A","B","C"]
    assert all(
        result.metadata["retrieval_methods"]==["semantic"]
        for result in results
    )
def test_all_zero_weights_rejected(fusion,rankings):
    with pytest.raises(ValueError,match="At least one"):
        fusion.fuse(
            rankings,
            weights={"semantic":0.0,"bm25":0.0}
        )
def test_missing_weight(fusion,rankings):
    with pytest.raises(ValueError,match="match retrieval methods"):
        fusion.fuse(rankings,weights={"semantic":1.0})
def test_extra_weight(fusion,rankings):
    with pytest.raises(ValueError,match="match retrieval methods"):
        fusion.fuse(
            rankings,
            weights={"semantic":1.0,"bm25":1.0,"extra":1.0}
        )
@pytest.mark.parametrize("weight",[-1,float("nan"),float("inf"),True,"1",None])
def test_invalid_method_weight(fusion,rankings,weight):
    with pytest.raises(ValueError):
        fusion.fuse(
            rankings,
            weights={"semantic":weight,"bm25":1.0}
        )
def test_invalid_weights_type(fusion,rankings):
    with pytest.raises(TypeError):
        fusion.fuse(rankings,weights=[0.5,0.5])
def test_invalid_rankings_type(fusion):
    with pytest.raises(TypeError):
        fusion.fuse([])
@pytest.mark.parametrize("method",[""," ",None])
def test_invalid_method_name(fusion,method):
    with pytest.raises(ValueError):
        fusion.fuse({method:[]})
def test_invalid_ranking_list(fusion):
    with pytest.raises(TypeError):
        fusion.fuse({"semantic":None})
def test_invalid_document_type(fusion):
    with pytest.raises(TypeError):
        fusion.fuse({"semantic":["A"]})
@pytest.mark.parametrize("chunk_id",[""," ",None])
def test_invalid_chunk_id(fusion,chunk_id):
    document=create_document(chunk_id)
    with pytest.raises(ValueError):
        fusion.fuse({"semantic":[document]})
@pytest.mark.parametrize("content",[""," ",123,None])
def test_invalid_document_content(fusion,content):
    document=create_document()
    document.page_content=content
    with pytest.raises(ValueError):
        fusion.fuse({"semantic":[document]})
@pytest.mark.parametrize("score",[float("nan"),float("inf"),float("-inf"),True,"0.9",None])
def test_invalid_document_score(fusion,score):
    document=create_document(score=score)
    with pytest.raises(ValueError):
        fusion.fuse({"semantic":[document]})
def test_negative_original_score_allowed(fusion):
    document=create_document(score=-0.5)
    results=fusion.fuse({"semantic":[document]})
    assert results[0].score==pytest.approx(1/61)
    assert results[0].metadata["retrieval_scores"]["semantic"]==-0.5
def test_invalid_metadata(fusion):
    document=create_document()
    document.metadata=None
    with pytest.raises(TypeError):
        fusion.fuse({"semantic":[document]})
def test_duplicate_within_ranking(fusion):
    with pytest.raises(ValueError,match="Duplicate chunk"):
        fusion.fuse({
            "semantic":[create_document("A"),create_document("A")]
        })
def test_content_mismatch(fusion):
    with pytest.raises(ValueError,match="Content mismatch"):
        fusion.fuse({
            "semantic":[create_document("A",content="Python functions")],
            "bm25":[create_document("A",content="FastAPI middleware")]
        })
@pytest.mark.parametrize("field",["source","framework","topic"])
def test_metadata_mismatch(fusion,field):
    first=create_document("A")
    second=create_document("A")
    second.metadata[field]="different"
    with pytest.raises(ValueError,match="Metadata mismatch"):
        fusion.fuse({"semantic":[first],"bm25":[second]})
def test_additional_metadata_preserved(fusion):
    first=create_document("A",metadata={"source":"docs"})
    second=create_document("A",metadata={"source":"docs","version":"3.11"})
    result=fusion.fuse({"bm25":[first],"semantic":[second]})[0]
    assert result.metadata["version"]=="3.11"
def test_original_scores_preserved(fusion,rankings):
    result=fusion.fuse(rankings)[0]
    assert result.metadata["retrieval_scores"]=={
        "semantic":0.87,
        "bm25":18.5
    }
def test_original_ranks_preserved(fusion,rankings):
    result=fusion.fuse(rankings)[0]
    assert result.metadata["retrieval_ranks"]=={
        "semantic":2,
        "bm25":1
    }
def test_fusion_contributions(fusion,rankings):
    result=fusion.fuse(rankings)[0]
    contributions=result.metadata["fusion_contributions"]
    assert contributions["semantic"]==pytest.approx(1/62)
    assert contributions["bm25"]==pytest.approx(1/61)
    assert sum(contributions.values())==pytest.approx(result.score)
def test_fusion_metadata(fusion,rankings):
    results=fusion.fuse(rankings)
    for rank,result in enumerate(results,start=1):
        assert result.metadata["retrieval_method"]=="rrf"
        assert result.metadata["fusion_rank"]==rank
        assert result.metadata["fusion_score"]==result.score
        assert result.metadata["rrf_k"]==60
def test_weights_preserved(fusion,rankings):
    weights={"semantic":0.7,"bm25":0.3}
    result=fusion.fuse(rankings,weights=weights)[0]
    assert result.metadata["fusion_weights"]==weights
def test_deterministic_tie_breaking(fusion):
    results=fusion.fuse({
        "semantic":[create_document("B")],
        "bm25":[create_document("A")]
    })
    assert [result.chunk_id for result in results]==["A","B"]
def test_method_order_independence(fusion,rankings):
    reversed_rankings=dict(reversed(list(rankings.items())))
    assert fusion.fuse(rankings)==fusion.fuse(reversed_rankings)
def test_original_documents_not_modified(fusion,rankings):
    original=deepcopy(rankings)
    fusion.fuse(rankings)
    assert rankings==original
def test_nested_metadata_isolation(fusion):
    document=create_document(metadata={"tags":["python"]})
    result=fusion.fuse({"semantic":[document]})[0]
    result.metadata["tags"].append("fastapi")
    assert document.metadata["tags"]==["python"]
def test_multiple_retrieval_methods(fusion):
    results=fusion.fuse({
        "semantic":[create_document("A")],
        "bm25":[create_document("A")],
        "title_search":[create_document("A")]
    })
    assert len(results)==1
    assert results[0].score==pytest.approx(3/61)
    assert len(results[0].metadata["retrieval_methods"])==3
def test_original_score_magnitude_does_not_affect_rrf(fusion):
    first=fusion.fuse({
        "semantic":[create_document("A",0.9)],
        "bm25":[create_document("B",1000)]
    })
    second=fusion.fuse({
        "semantic":[create_document("A",0.1)],
        "bm25":[create_document("B",1)]
    })
    assert [result.chunk_id for result in first]==[
        result.chunk_id for result in second
    ]
    assert [result.score for result in first]==[
        result.score for result in second
    ]
def test_heap_and_full_sort_consistency(fusion,rankings):
    full_results=fusion.fuse(rankings)
    heap_results=fusion.fuse(rankings,top_k=3)
    assert heap_results==full_results[:3]
def test_empty_rankings_with_empty_weights(fusion):
    assert fusion.fuse({},weights={})==[]
def test_fusion_score_overflow():
    fusion=RankFusion(k=1)
    rankings={
        f"method_{index}":[create_document("A")]
        for index in range(4)
    }
    weights={method:1.7e308 for method in rankings}
    with pytest.raises(ValueError,match="Fusion score must be finite"):
        fusion.fuse(rankings,weights=weights)
