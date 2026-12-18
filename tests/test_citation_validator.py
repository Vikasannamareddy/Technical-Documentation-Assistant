import pytest
from app.context.context_models import ContextDocument
from app.generation.citation_validator import CitationValidator
@pytest.fixture
def validator():
    return CitationValidator()
@pytest.fixture
def citation_map():
    return {
        f"S{index}":ContextDocument(
            citation_id=f"S{index}",
            chunk_id=f"chunk-{index}",
            content=f"Documentation content {index}",
            source=f"https://example.com/docs/{index}",
            title=f"Documentation {index}",
            framework="python",
            topic="exceptions",
            retrieval_score=0.9,
            retrieval_rank=index,
            token_count=30
        )
        for index in range(1,4)
    }
@pytest.mark.parametrize(
    "answer,expected",
    [
        ("Answer [S1]",("S1",)),
        ("Answer [S1] and [S2]",("S1","S2")),
        ("[S2] [S1] [S2]",("S2","S1")),
        ("[S1, S2]",("S1","S2")),
        ("[S3] [S1,S2]",("S3","S1","S2")),
        ("[S10]",("S10",)),
        ("[S0]",("S0",)),
        ("No citations",()),
        ("",()),
        ("[1] [S] [source]",())
    ]
)
def test_extract_ids(validator,answer,expected):
    assert validator.extract_citation_ids(answer)==expected
def test_valid_citations(validator,citation_map):
    result=validator.validate(
        "Answer [S1] [S2]",
        citation_map
    )
    assert result.is_valid is True
    assert result.valid_ids==("S1","S2")
    assert result.invalid_ids==()
    assert len(result.citations)==2
def test_invalid_citation(validator,citation_map):
    result=validator.validate(
        "Answer [S1] [S9]",
        citation_map
    )
    assert result.is_valid is False
    assert result.valid_ids==("S1",)
    assert result.invalid_ids==("S9",)
def test_empty_answer(validator,citation_map):
    result=validator.validate("",citation_map)
    assert result.has_citations is False
    assert result.citations==()
def test_empty_map(validator):
    result=validator.validate("Answer [S1]",{})
    assert result.invalid_ids==("S1",)
def test_source_mapping(validator,citation_map):
    result=validator.validate(
        "Answer [S1]",
        citation_map
    )
    citation=result.citations[0]
    original=citation_map["S1"]
    assert citation.chunk_id==original.chunk_id
    assert citation.source==original.source
    assert citation.title==original.title
    assert citation.content==original.content
    assert citation.framework==original.framework
    assert citation.topic==original.topic
def test_duplicate_citations(validator,citation_map):
    result=validator.validate(
        "[S1] [S1] [S1]",
        citation_map
    )
    assert len(result.citations)==1
@pytest.mark.parametrize(
    "answer",
    [None,123,[],{}]
)
def test_invalid_answer(validator,answer):
    with pytest.raises(TypeError):
        validator.extract_citation_ids(answer)
def test_invalid_map(validator):
    with pytest.raises(TypeError):
        validator.validate("Answer [S1]",[])
