from pathlib import Path
from uuid import UUID, uuid4
from app.models.document_chunk import DocumentChunk
from app.services.document_parser import extract_text
from app.services.text_chunker import chunk_text, estimate_tokens
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.services.embedding_service import generate_embedding
from app.db.dependencies import get_db
from app.models.document import Document
from app.schemas.document import DocumentResponse

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, TXT, and DOCX files are supported.",
        )

    suffix = Path(file.filename or "").suffix
    stored_filename = f"{uuid4()}{suffix}"
    storage_path = UPLOAD_DIR / stored_filename

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    storage_path.write_bytes(content)

    document = Document(
        filename=file.filename or stored_filename,
        content_type=file.content_type or "application/octet-stream",
        status="uploaded",
        storage_path=str(storage_path),
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


@router.get(
    "",
    response_model=list[DocumentResponse],
)
def list_documents(
    db: Session = Depends(get_db),
):
    statement = select(Document).order_by(Document.created_at.desc())
    documents = db.scalars(statement).all()

    return documents


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document(
    document_id: UUID,
    db: Session = Depends(get_db),
):
    document = db.get(Document, document_id)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document

@router.post(
    "/{document_id}/process",
    status_code=status.HTTP_200_OK,
)
def process_document(
    document_id: UUID,
    db: Session = Depends(get_db),
):
    document = db.get(Document, document_id)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    if not document.storage_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document has no storage path.",
        )

    try:
        text = extract_text(
            document.storage_path,
            document.content_type,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No extractable text found in document.",
        )

    existing_chunks = db.scalars(
        select(DocumentChunk).where(
            DocumentChunk.document_id == document.id
        )
    ).all()

    for chunk in existing_chunks:
        db.delete(chunk)

    chunks = chunk_text(text)

    for index, chunk_content in enumerate(chunks):
        embedding = generate_embedding(chunk_content)

        db.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=index,
                content=chunk_content,
                token_estimate=estimate_tokens(chunk_content),
                embedding=embedding,
        )
    )

    document.status = "processed"

    db.commit()

    return {
        "document_id": str(document.id),
        "status": document.status,
        "characters_extracted": len(text),
        "chunks_created": len(chunks),
    }