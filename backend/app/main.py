from fastapi import FastAPI
from app.api.routes.search import router as search_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.core.config import settings
from app.api.routes.rag import router as rag_router

app = FastAPI(
    title=settings.app_name,
    description="Production-grade Agentic RAG and LLM Evaluation Platform",
    version=settings.app_version,
    debug=settings.debug,
)

app.include_router(health_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(rag_router)

@app.get("/")
def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "status": "running",
    }