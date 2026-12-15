from dataclasses import dataclass,field
from enum import IntEnum
class RelevanceGrade(IntEnum):
    IRRELEVANT=0
    PARTIALLY_RELEVANT=1
    RELEVANT=2
    HIGHLY_RELEVANT=3
@dataclass
class RelevanceJudgment:
    query_id:str
    chunk_id:str
    relevance:int
    source:str
    notes:str=""
    def __post_init__(self):
        if not isinstance(self.query_id,str) or not self.query_id.strip():
            raise ValueError("Query ID cannot be empty")
        if not isinstance(self.chunk_id,str) or not self.chunk_id.strip():
            raise ValueError("Chunk ID cannot be empty")
        if type(self.relevance) is not int or self.relevance not in (0,1,2,3):
            raise ValueError("Relevance grade must be an integer between 0 and 3")
    @property
    def is_relevant(self)->bool:
        return self.relevance>=RelevanceGrade.RELEVANT
@dataclass
class QueryGroundTruth:
    query_id:str
    query:str
    answerable:bool
    judgments:list[RelevanceJudgment]=field(default_factory=list)
    def __post_init__(self):
        if not self.query_id.strip():
            raise ValueError("Query ID cannot be empty")
        if not self.query.strip():
            raise ValueError("Query cannot be empty")
        chunk_ids=set()
        for judgment in self.judgments:
            if judgment.query_id!=self.query_id:
                raise ValueError("Judgment query ID mismatch")
            if judgment.chunk_id in chunk_ids:
                raise ValueError("Duplicate chunk judgment")
            chunk_ids.add(judgment.chunk_id)
    def get_relevance(self,chunk_id:str)->int|None:
        for judgment in self.judgments:
            if judgment.chunk_id==chunk_id:
                return judgment.relevance
        return None
    def get_relevant_chunk_ids(self,min_grade:int=2)->set[str]:
        if min_grade not in (1,2,3):
            raise ValueError("Minimum grade must be between 1 and 3")
        return {
            judgment.chunk_id
            for judgment in self.judgments
            if judgment.relevance>=min_grade
        }
    def get_relevance_map(self)->dict[str,int]:
        return {
            judgment.chunk_id:judgment.relevance
            for judgment in self.judgments
        }
    def add_judgment(self,judgment:RelevanceJudgment)->None:
        if judgment.query_id!=self.query_id:
            raise ValueError("Judgment query ID mismatch")
        for index,existing in enumerate(self.judgments):
            if existing.chunk_id==judgment.chunk_id:
                self.judgments[index]=judgment
                return
        self.judgments.append(judgment)
