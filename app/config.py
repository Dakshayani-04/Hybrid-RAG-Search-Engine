"""Configuration management using Pydantic Settings."""
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Keys
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    cohere_api_key: str = Field(default="", env="COHERE_API_KEY")
    pinecone_api_key: str = Field(default="", env="PINECONE_API_KEY")
    pinecone_environment: str = Field(default="", env="PINECONE_ENVIRONMENT")
    pinecone_index_name: str = Field(default="hybrid-rag-index", env="PINECONE_INDEX_NAME")
    weaviate_url: str = Field(default="http://localhost:8080", env="WEAVIATE_URL")
    weaviate_api_key: str = Field(default="", env="WEAVIATE_API_KEY")
    
    # Application Settings
    vector_db_provider: Literal["pinecone", "weaviate", "local"] = Field(
        default="local", env="VECTOR_DB_PROVIDER"
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", 
        env="EMBEDDING_MODEL"
    )
    rerank_model: str = Field(
        default="BAAI/bge-reranker-base", 
        env="RERANK_MODEL"
    )
    llm_model: str = Field(default="gpt-3.5-turbo", env="LLM_MODEL")
    max_tokens: int = Field(default=500, env="MAX_TOKENS")
    temperature: float = Field(default=0.7, env="TEMPERATURE")
    
    # Search Configuration
    top_k_vector: int = Field(default=10, env="TOP_K_VECTOR")
    top_k_bm25: int = Field(default=10, env="TOP_K_BM25")
    top_k_rerank: int = Field(default=5, env="TOP_K_RERANK")
    bm25_weight: float = Field(default=0.3, env="BM25_WEIGHT")
    vector_weight: float = Field(default=0.7, env="VECTOR_WEIGHT")
    
    # Server Configuration
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    reload: bool = Field(default=True, env="RELOAD")
    log_level: str = Field(default="info", env="LOG_LEVEL")
    
    # Data Paths
    documents_dir: str = Field(default="data/documents", env="DOCUMENTS_DIR")
    index_dir: str = Field(default="data/index", env="INDEX_DIR")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
