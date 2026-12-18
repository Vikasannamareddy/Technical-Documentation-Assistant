import re
from app.context.context_models import ContextDocument
from app.generation.generation_models import (
    Citation,
    CitationValidationResult
)
class CitationValidator:
    CITATION_PATTERN=re.compile(
        r"\[(S[0-9]+)\]"
    )
    CITATION_GROUP_PATTERN=re.compile(
        r"\[(S[0-9]+(?:\s*,\s*S[0-9]+)+)\]"
    )
    @classmethod
    def extract_citation_ids(
        cls,
        answer:str
    )->tuple[str,...]:
        if not isinstance(answer,str):
            raise TypeError(
                "answer must be a string"
            )
        matches=[]
        for match in cls.CITATION_PATTERN.finditer(answer):
            matches.append(
                (match.start(),[match.group(1)])
            )
        for match in cls.CITATION_GROUP_PATTERN.finditer(answer):
            ids=re.findall(
                r"S[0-9]+",
                match.group(1)
            )
            matches.append(
                (match.start(),ids)
            )
        matches.sort(
            key=lambda item:item[0]
        )
        ordered_ids=[
            citation_id
            for _,ids in matches
            for citation_id in ids
        ]
        return tuple(
            dict.fromkeys(ordered_ids)
        )
    def validate(
        self,
        answer:str,
        citation_map:dict[str,ContextDocument]
    )->CitationValidationResult:
        if not isinstance(citation_map,dict):
            raise TypeError(
                "citation_map must be a dictionary"
            )
        cited_ids=self.extract_citation_ids(
            answer
        )
        valid_ids=[]
        invalid_ids=[]
        citations=[]
        for citation_id in cited_ids:
            document=citation_map.get(
                citation_id
            )
            if document is None:
                invalid_ids.append(
                    citation_id
                )
                continue
            valid_ids.append(
                citation_id
            )
            citations.append(
                Citation(
                    citation_id=citation_id,
                    chunk_id=document.chunk_id,
                    source=document.source,
                    title=document.title,
                    framework=document.framework,
                    topic=document.topic,
                    content=document.content
                )
            )
        return CitationValidationResult(
            cited_ids=cited_ids,
            valid_ids=tuple(valid_ids),
            invalid_ids=tuple(invalid_ids),
            citations=tuple(citations)
        )
