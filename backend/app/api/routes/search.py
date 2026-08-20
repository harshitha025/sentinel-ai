from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.dependencies import get_db
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.schemas.search import SearchRequest, SearchResult
from app.services.embedding_service import generate_embedding

router = APIRouter(
    prefix="/search",
    tags=["search"],
)


@router.post(
    "/semantic",
    response_model=list[SearchResult],
)
def semantic_search(
    payload: SearchRequest,
    db: Session = Depends(get_db),
):
    query_embedding = generate_embedding(payload.query)

    distance = DocumentChunk.embedding.cosine_distance(query_embedding)

    statement = (
        select(
            DocumentChunk.id.label("chunk_id"),
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            (1 - distance).label("similarity"),
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(DocumentChunk.embedding.is_not(None))
        .order_by(distance)
        .limit(payload.top_k)
    )

    rows = db.execute(statement).all()

    return [
        SearchResult(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            filename=row.filename,
            chunk_index=row.chunk_index,
            content=row.content,
            similarity=float(row.similarity),
        )
        for row in rows
    ]