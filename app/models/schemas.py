"""Pydantic models for API requests and responses."""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class Document(BaseModel):
    """Document model for indexing."""
    content: str = Field(..., description="Document content")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    doc_id: Optional[str] = Field(None, description="Unique document ID")


class SearchRequest(BaseModel):
    """Search request model."""
    query: str = Field(..., description="Search query", min_length=1)
    top_k: int = Field(default=5, description="Number of results to return", ge=1, le=50)
    use_rerank: bool = Field(default=True, description="Whether to use re-ranking")
    filters: Optional[Dict[str, Any]] = Field(None, description="Metadata filters")


class SearchResult(BaseModel):
    """Individual search result."""
    content: str = Field(..., description="Document content")
    score: float = Field(..., description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    doc_id: str = Field(..., description="Document ID")


class SearchResponse(BaseModel):
    """Search response model."""
    query: str = Field(..., description="Original query")
    results: List[SearchResult] = Field(..., description="Search results")
    total_results: int = Field(..., description="Total number of results")
    bm25_count: int = Field(..., description="Results from BM25")
    vector_count: int = Field(..., description="Results from vector search")
    reranked: bool = Field(..., description="Whether results were re-ranked")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class ChatRequest(BaseModel):
    """Chat request model."""
    query: str = Field(..., description="User query", min_length=1)
    conversation_id: Optional[str] = Field(None, description="Conversation ID for context")
    top_k: int = Field(default=5, description="Number of context documents", ge=1, le=20)
    stream: bool = Field(default=False, description="Stream response")
    system_prompt: Optional[str] = Field(None, description="Custom system prompt")


class ChatResponse(BaseModel):
    """Chat response model."""
    query: str = Field(..., description="User query")
    answer: str = Field(..., description="Generated answer")
    sources: List[SearchResult] = Field(..., description="Source documents")
    conversation_id: str = Field(..., description="Conversation ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")
    model: str = Field(..., description="LLM model used")


class IndexRequest(BaseModel):
    """Request to index documents."""
    documents: List[Document] = Field(..., description="Documents to index")
    batch_size: int = Field(default=100, description="Batch size for indexing", ge=1, le=1000)


class IndexResponse(BaseModel):
    """Response from indexing operation."""
    success: bool = Field(..., description="Whether indexing succeeded")
    documents_indexed: int = Field(..., description="Number of documents indexed")
    message: str = Field(..., description="Status message")
    errors: List[str] = Field(default_factory=list, description="Any errors encountered")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    vector_db: str = Field(..., description="Vector database provider")
    models: Dict[str, str] = Field(..., description="Configured models")
