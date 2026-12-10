from dataclasses import dataclass, field
from typing import Any
@dataclass
class EmbeddedDocument:
    chunk_id: str
    page_content: str
    embedding: list[float]
    metadata: dict[str, Any] = field(
        default_factory=dict
    )