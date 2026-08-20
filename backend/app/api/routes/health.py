from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "sentinel-ai-api",
    }


@router.get("/health/db")
def database_health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "postgresql",
        }

    except SQLAlchemyError as exc:
        return {
            "status": "unhealthy",
            "database": "postgresql",
            "error": str(exc),
        }