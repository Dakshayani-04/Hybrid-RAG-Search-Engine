"""FastAPI routes for search operations."""
from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from app.models.schemas import (
    SearchRequest,
    SearchResponse,
    IndexRequest,
    IndexResponse
)
from app.services.search_service import SearchService
from app.api.dependencies import get_search_service

router = APIRouter(prefix="/api/v1", tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    search_service: SearchService = Depends(get_search_service)
):
    """Search for documents using hybrid search.
    
    Args:
        request: Search request parameters
        search_service: Search service instance
        
    Returns:
        Search results with metadata
        
    Raises:
        HTTPException: If search fails
    """
    try:
        result = search_service.search(
            query=request.query,
            top_k=request.top_k,
            use_rerank=request.use_rerank,
            filters=request.filters
        )
        return SearchResponse(**result)
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/index", response_model=IndexResponse)
async def index_documents(
    request: IndexRequest,
    search_service: SearchService = Depends(get_search_service)
):
    """Index documents for search.
    
    Args:
        request: Index request with documents
        search_service: Search service instance
        
    Returns:
        Indexing results
        
    Raises:
        HTTPException: If indexing fails
    """
    try:
        # Convert Pydantic models to dictionaries
        documents = [doc.model_dump() for doc in request.documents]
        
        result = search_service.index_documents(
            documents=documents,
            do_chunking=True
        )
        return IndexResponse(**result)
    except Exception as e:
        logger.error(f"Indexing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_stats(
    search_service: SearchService = Depends(get_search_service)
):
    """Get search engine statistics.
    
    Args:
        search_service: Search service instance
        
    Returns:
        Statistics dictionary
    """
    try:
        stats = search_service.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
