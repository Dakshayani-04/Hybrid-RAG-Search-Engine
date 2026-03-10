"""FastAPI routes for RAG chat operations."""
from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_service import RAGService
from app.api.dependencies import get_rag_service

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service)
):
    """Chat with RAG-powered AI assistant.
    
    Args:
        request: Chat request with query
        rag_service: RAG service instance
        
    Returns:
        Generated answer with sources
        
    Raises:
        HTTPException: If chat fails
    """
    try:
        result = rag_service.generate_answer(
            query=request.query,
            top_k=request.top_k,
            conversation_id=request.conversation_id,
            system_prompt=request.system_prompt,
            use_rerank=True
        )
        
        # Check for errors
        if 'error' in result:
            raise HTTPException(status_code=500, detail=result['error'])
        
        return ChatResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/conversation/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    rag_service: RAGService = Depends(get_rag_service)
):
    """Get conversation history.
    
    Args:
        conversation_id: Conversation ID
        rag_service: RAG service instance
        
    Returns:
        Conversation history
    """
    try:
        history = rag_service.get_conversation_history(conversation_id)
        return {
            "conversation_id": conversation_id,
            "history": history
        }
    except Exception as e:
        logger.error(f"Error retrieving conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/conversation/{conversation_id}")
async def clear_conversation(
    conversation_id: str,
    rag_service: RAGService = Depends(get_rag_service)
):
    """Clear conversation history.
    
    Args:
        conversation_id: Conversation ID
        rag_service: RAG service instance
        
    Returns:
        Success message
    """
    try:
        rag_service.clear_conversation(conversation_id)
        return {
            "message": f"Conversation {conversation_id} cleared successfully"
        }
    except Exception as e:
        logger.error(f"Error clearing conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))
