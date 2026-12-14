from dataclasses import dataclass, field
from typing import Any

@dataclass
class RetrievedDocument:
    chunk_id: str
    page_content: str
    score: float
    metadata: dict[str, Any] = field(
        default_factory=dict
    )
