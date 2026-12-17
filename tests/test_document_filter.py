
from dataclasses import dataclass,field
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from app.context.document_filter import (
    DocumentFilter,
    DocumentFilterResult,
    RankedDocument
)
@dataclass
class MockDocument:
    chunk_id:str
    page_content:str
    score:float=0.5
    metadata:dict=field(
        default_factory=lambda:{
            "source":"https://docs.python.org/3.11/tutorial/errors.html",
            "framework":"python",
            "topic":"exceptions",
            "title":"Errors and Exceptions"
        }
    )
@pytest.fixture(autouse=True)
def mock_settings():
    settings=SimpleNamespace(
        CONTEXT_ENABLE_DEDUPLICATION=True,
        CONTEXT_ENABLE_NEAR_DUPLICATE_FILTER=True,
        CONTEXT_DUPLICATE_SIMILARITY_THRESHOLD=0.90,
        CONTEXT_MIN_DOCUMENT_CHARS=30
    )
    with patch(
        "app.context.document_filter.get_settings",
        return_value=settings
    ):
        yield settings
@pytest.fixture
def document_filter():
    return DocumentFilter(
        enable_deduplication=True,
        enable_near_duplicate_filter=True,
        similarity_threshold=0.90,
        min_document_chars=30,
        shingle_size=3,
        min_shingles=20
    )
@pytest.fixture
def long_content():
    return (
        "Python exception handling allows developers to manage "
        "unexpected errors during program execution. The interpreter "
        "searches for an appropriate exception handler when an error "
        "occurs. Exception handlers can recover from failures and "
        "allow the application to continue running normally. "
        "Specific exception types help developers distinguish "
        "between different categories of runtime problems."
    )
def test_default_configuration():
    document_filter=DocumentFilter()
    assert document_filter.enable_deduplication is True
    assert document_filter.enable_near_duplicate_filter is True
    assert document_filter.similarity_threshold==0.90
    assert document_filter.min_document_chars==30
    assert document_filter.shingle_size==3
    assert document_filter.min_shingles==20
def test_configuration_from_settings(mock_settings):
    mock_settings.CONTEXT_ENABLE_DEDUPLICATION=False
    mock_settings.CONTEXT_ENABLE_NEAR_DUPLICATE_FILTER=False
    mock_settings.CONTEXT_DUPLICATE_SIMILARITY_THRESHOLD=0.85
    mock_settings.CONTEXT_MIN_DOCUMENT_CHARS=50
    document_filter=DocumentFilter()
    assert document_filter.enable_deduplication is False
    assert document_filter.enable_near_duplicate_filter is False
    assert document_filter.similarity_threshold==0.85
    assert document_filter.min_document_chars==50
def test_configuration_overrides_settings(mock_settings):
    mock_settings.CONTEXT_MIN_DOCUMENT_CHARS=100
    document_filter=DocumentFilter(
        enable_deduplication=False,
        enable_near_duplicate_filter=False,
        similarity_threshold=0.80,
        min_document_chars=10,
        shingle_size=2,
        min_shingles=5
    )
    assert document_filter.enable_deduplication is False
    assert document_filter.enable_near_duplicate_filter is False
    assert document_filter.similarity_threshold==0.80
    assert document_filter.min_document_chars==10
    assert document_filter.shingle_size==2
    assert document_filter.min_shingles==5
def test_empty_documents(document_filter):
    result=document_filter.filter_documents([])
    assert isinstance(result,DocumentFilterResult)
    assert result.documents==()
    assert result.filtered_documents==()
    assert result.input_document_count==0
    assert result.accepted_count==0
    assert result.filtered_count==0
    assert result.latency_ms>=0
def test_valid_document(document_filter,long_content):
    document=MockDocument("chunk-1",long_content)
    result=document_filter.filter_documents([document])
    assert result.accepted_count==1
    assert result.filtered_count==0
    assert isinstance(result.documents[0],RankedDocument)
    assert result.documents[0].document.chunk_id=="chunk-1"
    assert result.documents[0].document.page_content==long_content
    assert result.documents[0].retrieval_rank==1
def test_preserve_retrieval_order(document_filter):
    documents=[
        MockDocument(
            "chunk-1",
            "Python exceptions help applications handle runtime errors.",
            0.2
        ),
        MockDocument(
            "chunk-2",
            "FastAPI supports asynchronous HTTP endpoint definitions.",
            0.9
        )
    ]
    result=document_filter.filter_documents(documents)
    assert [
        item.document.chunk_id
        for item in result.documents
    ]==["chunk-1","chunk-2"]
    assert [
        item.document.score
        for item in result.documents
    ]==[0.2,0.9]
def test_short_document(document_filter):
    document=MockDocument("chunk-1","Short text")
    result=document_filter.filter_documents([document])
    assert result.accepted_count==0
    assert result.filtered_count==1
    assert result.filtered_documents[0].reason=="short_document"
def test_document_at_minimum_character_limit(document_filter):
    document=MockDocument("chunk-1","a"*30)
    result=document_filter.filter_documents([document])
    assert result.accepted_count==1
    assert result.filtered_count==0
def test_document_below_minimum_character_limit(document_filter):
    document=MockDocument("chunk-1","a"*29)
    result=document_filter.filter_documents([document])
    assert result.accepted_count==0
    assert result.filtered_documents[0].reason=="short_document"
def test_short_document_surrounded_by_whitespace(document_filter):
    document=MockDocument(
        "chunk-1",
        " "*50+"Short text"+" "*50
    )
    result=document_filter.filter_documents([document])
    assert result.accepted_count==0
    assert result.filtered_documents[0].reason=="short_document"
def test_minimum_character_filter_disabled():
    document_filter=DocumentFilter(
        min_document_chars=0
    )
    document=MockDocument("chunk-1","pass")
    result=document_filter.filter_documents([document])
    assert result.accepted_count==1
def test_exact_duplicate(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-2",long_content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_count==1
    excluded=result.filtered_documents[0]
    assert excluded.reason=="exact_duplicate"
    assert excluded.duplicate_of=="chunk-1"
    assert excluded.retrieval_rank==2
def test_multiple_exact_duplicates(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-2",long_content),
        MockDocument("chunk-3",long_content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_count==2
    assert result.count_by_reason("exact_duplicate")==2
    assert all(
        item.duplicate_of=="chunk-1"
        for item in result.filtered_documents
    )
def test_exact_duplicate_retains_first_rank(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content,0.2),
        MockDocument("chunk-2",long_content,0.9)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.documents[0].document.chunk_id=="chunk-1"
    assert result.documents[0].document.score==0.2
def test_exact_duplicates_from_different_sources(
    document_filter,
    long_content
):
    first=MockDocument(
        "chunk-1",
        long_content
    )
    second=MockDocument(
        "chunk-2",
        long_content,
        metadata={
            "source":"https://example.com/another-source"
        }
    )
    result=document_filter.filter_documents([first,second])
    assert result.accepted_count==1
    assert result.filtered_count==1
    assert result.filtered_documents[0].reason=="exact_duplicate"
def test_duplicate_chunk_id(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument(
            "chunk-1",
            long_content+" Additional text."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_count==1
    assert result.filtered_documents[0].reason=="duplicate_chunk_id"
    assert result.filtered_documents[0].duplicate_of=="chunk-1"
def test_exact_duplicate_with_line_endings(document_filter):
    documents=[
        MockDocument(
            "chunk-1",
            "Python exception handling.\nUseful documentation."
        ),
        MockDocument(
            "chunk-2",
            "Python exception handling.\r\nUseful documentation."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_documents[0].reason=="exact_duplicate"
def test_exact_duplicate_with_surrounding_newlines(
    document_filter,
    long_content
):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument(
            "chunk-2",
            "\n\n"+long_content+"\n\n"
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_documents[0].reason=="exact_duplicate"
def test_normalize_windows_line_endings(document_filter):
    content="First line\r\nSecond line\r\nThird line"
    assert document_filter.normalize_content(content)==(
        "First line\nSecond line\nThird line"
    )
def test_normalize_carriage_returns(document_filter):
    content="First line\rSecond line"
    assert document_filter.normalize_content(content)==(
        "First line\nSecond line"
    )
def test_normalize_surrounding_newlines(document_filter):
    content="\n\nPython documentation\n\n"
    assert document_filter.normalize_content(content)==(
        "Python documentation"
    )
def test_normalization_preserves_indentation(document_filter):
    content="def greet():\n    return 'hello'"
    assert document_filter.normalize_content(content)==content
def test_normalization_preserves_spaces(document_filter):
    content="    Python  documentation    "
    assert document_filter.normalize_content(content)==content
def test_exact_hash_is_deterministic(document_filter):
    content="Python exception handling"
    first=document_filter.calculate_content_hash(content)
    second=document_filter.calculate_content_hash(content)
    assert first==second
    assert len(first)==64
def test_exact_hash_preserves_case(document_filter):
    first=document_filter.calculate_content_hash("user_id=100")
    second=document_filter.calculate_content_hash("USER_ID=100")
    assert first!=second
def test_exact_hash_preserves_indentation(document_filter):
    first=document_filter.calculate_content_hash(
        "if condition:\n    execute()"
    )
    second=document_filter.calculate_content_hash(
        "if condition:\nexecute()"
    )
    assert first!=second
def test_exact_hash_preserves_internal_whitespace(document_filter):
    first=document_filter.calculate_content_hash(
        "Python documentation"
    )
    second=document_filter.calculate_content_hash(
        "Python  documentation"
    )
    assert first!=second
def test_near_duplicate(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument(
            "chunk-2",
            long_content+" Additional details."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_count==1
    assert result.filtered_documents[0].reason=="near_duplicate"
    assert result.filtered_documents[0].duplicate_of=="chunk-1"
def test_near_duplicate_similarity_above_threshold(
    document_filter,
    long_content
):
    first=document_filter.create_shingles(long_content)
    second=document_filter.create_shingles(
        long_content+" Additional details."
    )
    similarity=document_filter.calculate_jaccard_similarity(
        first,
        second
    )
    assert similarity>=document_filter.similarity_threshold
    assert similarity<1.0
def test_near_duplicates_from_different_sources(
    document_filter,
    long_content
):
    first=MockDocument("chunk-1",long_content)
    second=MockDocument(
        "chunk-2",
        long_content+" Additional details.",
        metadata={
            "source":"https://example.com/another-source"
        }
    )
    result=document_filter.filter_documents([first,second])
    assert result.accepted_count==2
    assert result.filtered_count==0
def test_code_documents_skip_near_duplicate_filter(
    document_filter,
    long_content
):
    first=MockDocument(
        "chunk-1",
        long_content+"\ndef calculate():\n    return 1"
    )
    second=MockDocument(
        "chunk-2",
        long_content+"\ndef calculate():\n    return 2"
    )
    result=document_filter.filter_documents([first,second])
    assert result.accepted_count==2
    assert result.filtered_count==0
def test_identical_code_is_exact_duplicate(document_filter):
    content=(
        "def calculate_total(price,quantity):\n"
        "    return price*quantity"
    )
    documents=[
        MockDocument("chunk-1",content),
        MockDocument("chunk-2",content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_documents[0].reason=="exact_duplicate"
def test_short_shingle_sets_are_not_compared(document_filter):
    documents=[
        MockDocument(
            "chunk-1",
            "Python exception handling provides useful runtime protection."
        ),
        MockDocument(
            "chunk-2",
            "Python exception handling provides useful runtime protection mechanisms."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==2
    assert result.filtered_count==0
def test_unrelated_documents(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument(
            "chunk-2",
            "FastAPI supports dependency injection for managing "
            "database connections and authentication services."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==2
    assert result.filtered_count==0
@pytest.mark.parametrize(
    "document",
    [
        None,
        {},
        MockDocument("","Valid document content"),
        MockDocument("   ","Valid document content"),
        MockDocument(None,"Valid document content"),
        MockDocument(123,"Valid document content"),
        MockDocument("chunk-1",""),
        MockDocument("chunk-1","   "),
        MockDocument("chunk-1",None),
        MockDocument("chunk-1",123),
        MockDocument("chunk-1","Valid content",float("nan")),
        MockDocument("chunk-1","Valid content",float("inf")),
        MockDocument("chunk-1","Valid content",float("-inf")),
        MockDocument("chunk-1","Valid content",True),
        MockDocument("chunk-1","Valid content","0.5"),
        MockDocument("chunk-1","Valid content",None),
        MockDocument("chunk-1","Valid content",metadata=None),
        MockDocument("chunk-1","Valid content",metadata=[]),
        MockDocument("chunk-1","Valid content",metadata={}),
        MockDocument(
            "chunk-1",
            "Valid content",
            metadata={"source":""}
        ),
        MockDocument(
            "chunk-1",
            "Valid content",
            metadata={"source":"   "}
        ),
        MockDocument(
            "chunk-1",
            "Valid content",
            metadata={"source":None}
        ),
        MockDocument(
            "chunk-1",
            "Valid content",
            metadata={"source":123}
        )
    ]
)
def test_invalid_documents(document_filter,document):
    result=document_filter.filter_documents([document])
    assert result.accepted_count==0
    assert result.filtered_count==1
    assert result.filtered_documents[0].reason=="invalid_document"
    assert result.filtered_documents[0].retrieval_rank==1
def test_invalid_document_fallback_chunk_id(document_filter):
    result=document_filter.filter_documents([None])
    assert result.filtered_documents[0].chunk_id==(
        "invalid-document-1"
    )
def test_invalid_document_preserves_available_chunk_id(document_filter):
    document=MockDocument("chunk-123","")
    result=document_filter.filter_documents([document])
    assert result.filtered_documents[0].chunk_id=="chunk-123"
@pytest.mark.parametrize(
    "score",
    [-10.0,-5.0,0.0,0.5,10.0,100]
)
def test_valid_numeric_scores_are_allowed(
    document_filter,
    long_content,
    score
):
    document=MockDocument(
        "chunk-1",
        long_content,
        score
    )
    result=document_filter.filter_documents([document])
    assert result.accepted_count==1
    assert result.documents[0].document.score==score
def test_deduplication_disabled(long_content):
    document_filter=DocumentFilter(
        enable_deduplication=False,
        enable_near_duplicate_filter=False
    )
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-2",long_content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==2
    assert result.filtered_count==0
def test_near_duplicate_filter_disabled(long_content):
    document_filter=DocumentFilter(
        enable_deduplication=True,
        enable_near_duplicate_filter=False
    )
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument(
            "chunk-2",
            long_content+" Additional details."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==2
    assert result.filtered_count==0
def test_exact_filter_disabled_near_filter_enabled(long_content):
    document_filter=DocumentFilter(
        enable_deduplication=False,
        enable_near_duplicate_filter=True
    )
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-2",long_content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_documents[0].reason=="near_duplicate"
def test_duplicate_ids_rejected_when_deduplication_disabled(
    long_content
):
    document_filter=DocumentFilter(
        enable_deduplication=False,
        enable_near_duplicate_filter=False
    )
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-1",long_content)
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==1
    assert result.filtered_documents[0].reason=="duplicate_chunk_id"
def test_original_documents_are_not_modified(
    document_filter,
    long_content
):
    document=MockDocument("chunk-1",long_content)
    document.metadata["nested"]={"value":"original"}
    result=document_filter.filter_documents([document])
    copied=result.documents[0].document
    assert copied is not document
    assert copied.metadata is not document.metadata
    copied.page_content="Modified content"
    copied.score=999.0
    copied.metadata["nested"]["value"]="modified"
    assert document.page_content==long_content
    assert document.score==0.5
    assert document.metadata["nested"]["value"]=="original"
def test_original_rank_preserved_after_filtering(
    document_filter,
    long_content
):
    documents=[
        MockDocument("chunk-1","Short"),
        MockDocument("chunk-2",long_content),
        MockDocument("chunk-3",long_content),
        MockDocument(
            "chunk-4",
            "FastAPI provides support for validating HTTP requests."
        )
    ]
    result=document_filter.filter_documents(documents)
    assert [
        item.retrieval_rank
        for item in result.documents
    ]==[2,4]
    assert [
        item.retrieval_rank
        for item in result.filtered_documents
    ]==[1,3]
def test_filter_result_counts(document_filter,long_content):
    documents=[
        MockDocument("chunk-1",long_content),
        MockDocument("chunk-2",long_content),
        MockDocument("chunk-3","Short"),
        None
    ]
    result=document_filter.filter_documents(documents)
    assert result.input_document_count==4
    assert result.accepted_count==1
    assert result.filtered_count==3
    assert result.count_by_reason("exact_duplicate")==1
    assert result.count_by_reason("short_document")==1
    assert result.count_by_reason("invalid_document")==1
    assert result.count_by_reason("near_duplicate")==0
    assert result.latency_ms>=0
    assert (
        result.accepted_count+result.filtered_count
        ==result.input_document_count
    )
def test_all_documents_filtered(document_filter):
    documents=[
        None,
        MockDocument("chunk-1","Short"),
        MockDocument("chunk-2","")
    ]
    result=document_filter.filter_documents(documents)
    assert result.accepted_count==0
    assert result.filtered_count==3
    assert result.count_by_reason("invalid_document")==2
    assert result.count_by_reason("short_document")==1
def test_filter_state_is_independent_between_calls(
    document_filter,
    long_content
):
    document=MockDocument("chunk-1",long_content)
    first_result=document_filter.filter_documents([document])
    second_result=document_filter.filter_documents([document])
    assert first_result.accepted_count==1
    assert second_result.accepted_count==1
    assert second_result.filtered_count==0
def test_create_shingles(document_filter):
    shingles=document_filter.create_shingles(
        "Python handles exceptions using try blocks"
    )
    assert shingles=={
        ("Python","handles","exceptions"),
        ("handles","exceptions","using"),
        ("exceptions","using","try"),
        ("using","try","blocks")
    }
def test_create_shingles_with_insufficient_tokens(document_filter):
    assert document_filter.create_shingles(
        "Python exceptions"
    )==set()
def test_create_shingles_with_exact_token_count(document_filter):
    assert document_filter.create_shingles(
        "Python handles exceptions"
    )=={
        ("Python","handles","exceptions")
    }
def test_create_shingles_empty_content(document_filter):
    assert document_filter.create_shingles("")==set()
def test_create_shingles_preserves_case(document_filter):
    first=document_filter.create_shingles(
        "Python Handles Exceptions"
    )
    second=document_filter.create_shingles(
        "python handles exceptions"
    )
    assert first!=second
def test_create_shingles_preserves_punctuation(document_filter):
    shingles=document_filter.create_shingles(
        "value = 100"
    )
    assert shingles=={
        ("value","=","100")
    }
def test_create_shingles_removes_repeated_shingles(document_filter):
    shingles=document_filter.create_shingles(
        "a b c a b c"
    )
    assert shingles=={
        ("a","b","c"),
        ("b","c","a"),
        ("c","a","b")
    }
def test_custom_shingle_size():
    document_filter=DocumentFilter(shingle_size=2)
    shingles=document_filter.create_shingles(
        "Python handles exceptions"
    )
    assert shingles=={
        ("Python","handles"),
        ("handles","exceptions")
    }
def test_jaccard_identical_sets(document_filter):
    assert document_filter.calculate_jaccard_similarity(
        {"a","b"},
        {"a","b"}
    )==1.0
def test_jaccard_disjoint_sets(document_filter):
    assert document_filter.calculate_jaccard_similarity(
        {"a","b"},
        {"c","d"}
    )==0.0
def test_jaccard_partial_overlap(document_filter):
    assert document_filter.calculate_jaccard_similarity(
        {"a","b","c"},
        {"b","c","d"}
    )==pytest.approx(0.5)
def test_jaccard_empty_sets(document_filter):
    assert document_filter.calculate_jaccard_similarity(
        set(),
        set()
    )==0.0
def test_jaccard_one_empty_set(document_filter):
    assert document_filter.calculate_jaccard_similarity(
        {"a","b"},
        set()
    )==0.0
def test_jaccard_is_symmetric(document_filter):
    first={"a","b","c"}
    second={"b","c","d","e"}
    assert document_filter.calculate_jaccard_similarity(
        first,
        second
    )==document_filter.calculate_jaccard_similarity(
        second,
        first
    )
def test_jaccard_does_not_modify_input_sets(document_filter):
    first={"a","b"}
    second={"b","c"}
    document_filter.calculate_jaccard_similarity(
        first,
        second
    )
    assert first=={"a","b"}
    assert second=={"b","c"}
@pytest.mark.parametrize(
    "content",
    [
        "def greet():\n    return 'hello'",
        "class User:\n    pass",
        ">>> print('hello')",
        "```python\nprint('hello')\n```",
        "async def endpoint():\n    return {}",
        "@app.get('/')",
        "value=100",
        "    print('hello')",
        "import os",
        "from pathlib import Path",
        "if condition:\n    execute()",
        "for item in items:\n    print(item)",
        "while condition:\n    execute()",
        "try:\n    execute()",
        "except ValueError:\n    pass",
        "finally:\n    cleanup()",
        "with open('file.txt') as file:\n    content=file.read()",
        "\tprint('hello')"
    ]
)
def test_contains_code(document_filter,content):
    assert document_filter.contains_code(content) is True
@pytest.mark.parametrize(
    "content",
    [
        "",
        "Python provides exception handling mechanisms.",
        "FastAPI supports dependency injection.",
        "Applications can recover from unexpected runtime failures."
    ]
)
def test_plain_text_is_not_code(document_filter,content):
    assert document_filter.contains_code(content) is False
def test_long_plain_text_is_not_code(document_filter,long_content):
    assert document_filter.contains_code(long_content) is False
@pytest.mark.parametrize(
    "overrides",
    [
        {"enable_deduplication":"true"},
        {"enable_deduplication":1},
        {"enable_near_duplicate_filter":1},
        {"enable_near_duplicate_filter":"false"},
        {"similarity_threshold":0},
        {"similarity_threshold":-0.5},
        {"similarity_threshold":1.5},
        {"similarity_threshold":True},
        {"similarity_threshold":float("nan")},
        {"similarity_threshold":float("inf")},
        {"similarity_threshold":float("-inf")},
        {"similarity_threshold":"0.9"},
        {"min_document_chars":-1},
        {"min_document_chars":True},
        {"min_document_chars":1.5},
        {"min_document_chars":"30"},
        {"shingle_size":0},
        {"shingle_size":-1},
        {"shingle_size":1.5},
        {"shingle_size":True},
        {"shingle_size":"3"},
        {"min_shingles":0},
        {"min_shingles":-1},
        {"min_shingles":True},
        {"min_shingles":1.5},
        {"min_shingles":"20"}
    ]
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        DocumentFilter(**overrides)
@pytest.mark.parametrize(
    "threshold",
    [0.01,0.5,0.9,1.0]
)
def test_valid_similarity_thresholds(threshold):
    document_filter=DocumentFilter(
        similarity_threshold=threshold
    )
    assert document_filter.similarity_threshold==threshold
@pytest.mark.parametrize(
    "documents",
    [
        None,
        {},
        (),
        "invalid",
        123,
        set()
    ]
)
def test_invalid_document_container(document_filter,documents):
    with pytest.raises(TypeError):
        document_filter.filter_documents(documents)
