from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.dependencies import get_db
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.schemas.rag import (
    RAGRequest,
    RAGResponse,
    SourceItem,
)
from app.services.embedding_service import generate_embedding
from app.services.extractive_qa_service import extract_answer
from app.services.reranker_service import rerank_chunks


router = APIRouter(
    prefix="/rag",
    tags=["rag"],
)


RETRIEVAL_CANDIDATES = 8

# Do not use the reranker as a hard answer gate.
# Its job is to prioritize candidate chunks.
QA_CANDIDATES = 4

# Minimum QA confidence margin required before
# accepting an extracted answer.
MIN_QA_SCORE = 1.0


@router.post(
    "/answer",
    response_model=RAGResponse,
)
def answer_question(
    payload: RAGRequest,
    db: Session = Depends(get_db),
):
    query_embedding = generate_embedding(
        payload.query
    )

    distance = (
        DocumentChunk.embedding.cosine_distance(
            query_embedding
        )
    )

    statement = (
        select(
            DocumentChunk.document_id,
            Document.filename,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            (1 - distance).label(
                "vector_similarity"
            ),
        )
        .join(
            Document,
            Document.id
            == DocumentChunk.document_id,
        )
        .where(
            DocumentChunk.embedding.is_not(None)
        )
        .order_by(distance)
        .limit(RETRIEVAL_CANDIDATES)
    )

    rows = db.execute(statement).all()

    if not rows:
        return _not_found_response()

    reranked = rerank_chunks(
        payload.query,
        rows,
    )

    if not reranked:
        return _not_found_response()

    qa_results = []

    # Run extractive QA over several highly ranked
    # chunks rather than blindly trusting rank #1.
    for rank, item in enumerate(
        reranked[:QA_CANDIDATES],
        start=1,
    ):
        row = item["row"]

        result = extract_answer(
            question=payload.query,
            context=row.content,
        )

        if not result["supported"]:
            continue

        qa_score = float(
            result["score"]
        )

        if qa_score < MIN_QA_SCORE:
            continue

        qa_results.append(
            {
                "rank": rank,
                "item": item,
                "answer": result["answer"],
                "qa_score": qa_score,
            }
        )

    if not qa_results:
        return _not_found_response()

    # QA confidence is the primary signal because
    # the reranker only measures question/chunk
    # relevance, not whether the extracted span
    # actually answers the question.
    #
    # Rerank score is used only as a small
    # secondary signal.
    for candidate in qa_results:
        candidate["combined_score"] = (
            candidate["qa_score"]
            + (
                0.25
                * float(
                    candidate["item"][
                        "rerank_score"
                    ]
                )
            )
        )

    qa_results.sort(
        key=lambda candidate: (
            candidate["combined_score"]
        ),
        reverse=True,
    )

    best = qa_results[0]

    best_item = best["item"]
    best_row = best_item["row"]

    return RAGResponse(
        answer=best["answer"],
        sources=[
            SourceItem(
                document_id=(
                    best_row.document_id
                ),
                filename=best_row.filename,
                chunk_index=(
                    best_row.chunk_index
                ),
                similarity=float(
                    best_item[
                        "rerank_score"
                    ]
                ),
            )
        ],
        retrieval_count=1,
    )


def _not_found_response() -> RAGResponse:
    return RAGResponse(
        answer=(
            "I could not find that information "
            "in the provided documents."
        ),
        sources=[],
        retrieval_count=0,
    )