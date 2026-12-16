import math
import pytest
from app.retrieval.bm25_document import BM25Document
from app.retrieval.bm25_index import BM25Index
from app.retrieval.tokenizer import TechnicalTokenizer
from app.retrieval.retrieved_document import RetrievedDocument
@pytest.fixture
def documents():
    return [
        BM25Document("D1","python python functions",{"framework":"python","source":"python-docs","topic":"functions"}),
        BM25Document("D2","python classes objects",{"framework":"python","source":"python-docs","topic":"classes"}),
        BM25Document("D3","fastapi endpoints validation",{"framework":"fastapi","source":"fastapi-docs","topic":"validation"})
    ]
@pytest.fixture
def index(documents):
    index=BM25Index()
    index.build(documents)
    return index
def test_document_creation():
    document=BM25Document("D1","Python")
    assert document.chunk_id=="D1"
    assert document.page_content=="Python"
    assert document.metadata=={}
@pytest.mark.parametrize("chunk_id",[""," ",None,123])
def test_invalid_chunk_id(chunk_id):
    with pytest.raises(ValueError):
        BM25Document(chunk_id,"Python")
@pytest.mark.parametrize("content",[""," ",None,123])
def test_invalid_content(content):
    with pytest.raises(ValueError):
        BM25Document("D1",content)
def test_invalid_metadata():
    with pytest.raises(TypeError):
        BM25Document("D1","Python",[])
def test_index_initialization():
    index=BM25Index()
    assert index.k1==1.2
    assert index.b==0.75
    assert not index.is_built
@pytest.mark.parametrize("k1",[0,-1,float("inf"),float("nan")])
def test_invalid_k1(k1):
    with pytest.raises(ValueError):
        BM25Index(k1=k1)
@pytest.mark.parametrize("b",[-0.1,1.1,float("inf"),float("nan")])
def test_invalid_b(b):
    with pytest.raises(ValueError):
        BM25Index(b=b)
def test_custom_tokenizer():
    tokenizer=TechnicalTokenizer(expand_identifiers=False)
    index=BM25Index(tokenizer=tokenizer)
    index.build([BM25Document("D1","HTTPException")])
    assert index.get_document_frequency("httpexception")==1
    assert index.get_document_frequency("http")==0
def test_build_index(index):
    assert index.is_built
    assert index.total_documents==3
def test_empty_corpus():
    with pytest.raises(ValueError):
        BM25Index().build([])
def test_invalid_corpus_type():
    with pytest.raises(TypeError):
        BM25Index().build("Python")
def test_invalid_document_type():
    with pytest.raises(TypeError):
        BM25Index().build(["Python"])
def test_duplicate_chunk_ids():
    documents=[
        BM25Document("D1","Python"),
        BM25Document("D1","FastAPI")
    ]
    with pytest.raises(ValueError,match="Duplicate chunk ID"):
        BM25Index().build(documents)
def test_document_without_searchable_tokens():
    with pytest.raises(ValueError,match="no searchable tokens"):
        BM25Index().build([BM25Document("D1","!@#$")])
def test_inverted_index(index):
    assert index.inverted_index["python"]=={"D1":2,"D2":1}
def test_term_frequency(index):
    assert index.get_term_frequency("python","D1")==2
    assert index.get_term_frequency("python","D2")==1
    assert index.get_term_frequency("python","D3")==0
def test_unknown_term_frequency(index):
    assert index.get_term_frequency("unknown","D1")==0
def test_document_frequency(index):
    assert index.get_document_frequency("python")==2
    assert index.get_document_frequency("fastapi")==1
def test_unknown_document_frequency(index):
    assert index.get_document_frequency("unknown")==0
def test_case_insensitive_statistics(index):
    assert index.get_document_frequency("PYTHON")==2
    assert index.get_term_frequency("PYTHON","D1")==2
def test_document_lengths(index):
    assert index.document_lengths=={"D1":3,"D2":3,"D3":3}
def test_total_tokens(index):
    assert index.total_tokens==9
def test_average_document_length(index):
    assert index.average_document_length==pytest.approx(3.0)
def test_idf_calculation(index):
    expected=math.log(1+(3-2+0.5)/(2+0.5))
    assert index.get_idf("python")==pytest.approx(expected)
def test_rare_terms_have_higher_idf(index):
    assert index.get_idf("fastapi")>index.get_idf("python")
def test_unknown_idf(index):
    assert index.get_idf("unknown")==0.0
def test_exact_bm25_score(index):
    idf=math.log(1+(3-2+0.5)/(2+0.5))
    expected=idf*(2*(1.2+1))/(2+1.2)
    results=index.search("python")
    assert results[0].chunk_id=="D1"
    assert results[0].score==pytest.approx(expected)
def test_term_frequency_saturation():
    index=BM25Index(b=0)
    index.build([
        BM25Document("D1","python"),
        BM25Document("D2","python python"),
        BM25Document("D3","python "*10)
    ])
    results={result.chunk_id:result.score for result in index.search("python")}
    assert results["D3"]>results["D2"]>results["D1"]
    assert results["D3"]<10*results["D1"]
def test_document_length_normalization():
    index=BM25Index(b=0.75)
    index.build([
        BM25Document("D1","python"),
        BM25Document("D2","python programming language tutorial")
    ])
    results=index.search("python")
    assert results[0].chunk_id=="D1"
    assert results[0].score>results[1].score
def test_no_length_normalization():
    index=BM25Index(b=0)
    index.build([
        BM25Document("D1","python"),
        BM25Document("D2","python programming language tutorial")
    ])
    results=index.search("python")
    assert results[0].score==pytest.approx(results[1].score)
def test_search_ranking(index):
    results=index.search("python")
    assert [result.chunk_id for result in results]==["D1","D2"]
def test_top_k(index):
    results=index.search("python",top_k=1)
    assert len(results)==1
def test_top_k_larger_than_matches(index):
    assert len(index.search("python",top_k=100))==2
def test_no_matching_terms(index):
    assert index.search("biryani")==[]
def test_punctuation_only_query(index):
    assert index.search("!@#$")==[]
@pytest.mark.parametrize("query",[""," ","\n"])
def test_empty_query(index,query):
    with pytest.raises(ValueError):
        index.search(query)
@pytest.mark.parametrize("query",[None,123,[]])
def test_invalid_query_type(index,query):
    with pytest.raises(TypeError):
        index.search(query)
@pytest.mark.parametrize("top_k",[0,-1,1.5,True])
def test_invalid_top_k(index,top_k):
    with pytest.raises(ValueError):
        index.search("python",top_k=top_k)
def test_search_before_build():
    with pytest.raises(RuntimeError):
        BM25Index().search("python")
def test_repeated_query_terms(index):
    first=index.search("python")
    second=index.search("python python")
    assert [result.score for result in first]==[
        result.score for result in second
    ]
def test_multi_term_query(index):
    results=index.search("python classes")
    assert results[0].chunk_id=="D2"
def test_framework_filter(index):
    results=index.search("python fastapi",framework="fastapi")
    assert [result.chunk_id for result in results]==["D3"]
def test_source_filter(index):
    results=index.search("python fastapi",source="python-docs")
    assert {result.chunk_id for result in results}=={"D1","D2"}
def test_topic_filter(index):
    results=index.search("python",topic="classes")
    assert [result.chunk_id for result in results]==["D2"]
def test_combined_filters(index):
    results=index.search("python",framework="python",topic="functions")
    assert [result.chunk_id for result in results]==["D1"]
def test_filter_no_matches(index):
    assert index.search("python",framework="fastapi")==[]
@pytest.mark.parametrize("filters",[
    {"source":""},
    {"framework":" "},
    {"topic":123}
])
def test_invalid_filters(index,filters):
    with pytest.raises(ValueError):
        index.search("python",**filters)
def test_result_type(index):
    assert isinstance(index.search("python")[0],RetrievedDocument)
def test_result_metadata(index):
    result=index.search("python")[0]
    assert result.metadata["retrieval_method"]=="bm25"
    assert result.metadata["framework"]=="python"
def test_result_metadata_isolation(index):
    result=index.search("python")[0]
    result.metadata["framework"]="modified"
    assert index.documents["D1"].metadata["framework"]=="python"
def test_original_document_isolation(documents):
    index=BM25Index()
    index.build(documents)
    documents[0].metadata["framework"]="modified"
    assert index.documents["D1"].metadata["framework"]=="python"
def test_deterministic_tie_breaking():
    index=BM25Index()
    index.build([
        BM25Document("D2","python"),
        BM25Document("D1","python")
    ])
    assert [result.chunk_id for result in index.search("python")]==["D1","D2"]
def test_rebuild_index(index):
    index.build([BM25Document("NEW","docker containers")])
    assert index.total_documents==1
    assert index.search("python")==[]
    assert index.search("docker")[0].chunk_id=="NEW"
def test_failed_rebuild_preserves_index(index):
    with pytest.raises(ValueError):
        index.build([
            BM25Document("NEW","docker"),
            BM25Document("NEW","containers")
        ])
    assert index.total_documents==3
    assert index.search("python")[0].chunk_id=="D1"
def test_index_statistics(index):
    statistics=index.get_statistics()
    assert statistics["total_documents"]==3
    assert statistics["total_tokens"]==9
    assert statistics["vocabulary_size"]==7
    assert statistics["total_postings"]==8
    assert statistics["average_document_length"]==3
    assert statistics["minimum_document_length"]==3
    assert statistics["maximum_document_length"]==3
    assert statistics["build_latency_seconds"]>=0
def test_statistics_before_build():
    with pytest.raises(RuntimeError):
        BM25Index().get_statistics()
