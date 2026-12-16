from dataclasses import dataclass,field
from typing import Any
@dataclass
class BM25Document:
    chunk_id:str
    page_content:str
    metadata:dict[str,Any]=field(default_factory=dict)
    def __post_init__(self):
        if not isinstance(self.chunk_id,str) or not self.chunk_id.strip():
            raise ValueError("Chunk ID must be a non-empty string")
        if not isinstance(self.page_content,str) or not self.page_content.strip():
            raise ValueError("Page content must be a non-empty string")
        if not isinstance(self.metadata,dict):
            raise TypeError("Metadata must be a dictionary")
