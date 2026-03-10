"""Main FastAPI application."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger

from app.api import api_router
from app.models.schemas import HealthResponse
from app.config import settings
from app.utils.logger import setup_logging


# Setup logging
setup_logging(log_level=settings.log_level.upper())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    logger.info("Starting Hybrid RAG Search Engine")
    logger.info(f"Vector DB Provider: {settings.vector_db_provider}")
    logger.info(f"Embedding Model: {settings.embedding_model}")
    logger.info(f"LLM Model: {settings.llm_model}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Hybrid RAG Search Engine")


# Create FastAPI app
app = FastAPI(
    title="Hybrid RAG Search Engine",
    description="Advanced RAG system combining BM25, Vector Search, and Re-ranking",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)


@app.get("/", tags=["root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Hybrid RAG Search Engine API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc"
    }


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        vector_db=settings.vector_db_provider,
        models={
            "embedding": settings.embedding_model,
            "rerank": settings.rerank_model,
            "llm": settings.llm_model
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        log_level=settings.log_level.lower()
    )
