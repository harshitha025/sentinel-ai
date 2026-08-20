from uuid import UUID

from pydantic import BaseModel, Field


class RAGRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=10)
    similarity_threshold: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
    )


class SourceItem(BaseModel):
    document_id: UUID
    filename: str
    chunk_index: int
    similarity: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    retrieval_count: int