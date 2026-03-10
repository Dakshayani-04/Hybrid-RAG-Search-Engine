"""Dependency injection for API routes."""
from functools import lru_cache
from fastapi import Depends

from app.core.hybrid_search import HybridSearchEngine
from app.services.search_service import SearchService
from app.services.rag_service import RAGService
from app.config import settings


# Global instances (singleton pattern)
_search_engine = None
_search_service = None
_rag_service = None


def get_search_engine() -> HybridSearchEngine:
    """Get or create hybrid search engine instance.
    
    Returns:
        HybridSearchEngine instance
    """
    global _search_engine
    
    if _search_engine is None:
        _search_engine = HybridSearchEngine(
            bm25_weight=settings.bm25_weight,
            vector_weight=settings.vector_weight,
            embedding_model=settings.embedding_model,
            rerank_model=settings.rerank_model,
            index_dir=settings.index_dir
        )
        
        # Try to load existing indices
        _search_engine.load_indices()
    
    return _search_engine


def get_search_service(
    search_engine: HybridSearchEngine = Depends(get_search_engine)
) -> SearchService:
    """Get or create search service instance.
    
    Args:
        search_engine: HybridSearchEngine instance
        
    Returns:
        SearchService instance
    """
    global _search_service
    
    if _search_service is None:
        _search_service = SearchService(search_engine)
    
    return _search_service


def get_rag_service(
    search_engine: HybridSearchEngine = Depends(get_search_engine)
) -> RAGService:
    """Get or create RAG service instance.
    
    Args:
        search_engine: HybridSearchEngine instance
        
    Returns:
        RAGService instance
    """
    global _rag_service
    
    if _rag_service is None:
        _rag_service = RAGService(
            search_engine=search_engine,
            llm_model=settings.llm_model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens
        )
    
    return _rag_service
