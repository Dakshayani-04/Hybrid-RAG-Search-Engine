"""Search service for handling search operations."""
from typing import List, Dict, Any, Optional
from loguru import logger

from app.core.hybrid_search import HybridSearchEngine
from app.utils.document_processor import DocumentProcessor
from app.models.schemas import SearchResult
from app.config import settings


class SearchService:
    """Service for search operations."""
    
    def __init__(self, search_engine: HybridSearchEngine):
        """Initialize search service.
        
        Args:
            search_engine: Hybrid search engine instance
        """
        self.search_engine = search_engine
        self.doc_processor = DocumentProcessor()
        logger.info("Search service initialized")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        use_rerank: bool = True,
        filters: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Perform search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            use_rerank: Whether to use re-ranking
            filters: Optional metadata filters
            
        Returns:
            Search results with metadata
        """
        logger.info(f"Search request: {query[:100]}...")
        
        # Perform hybrid search
        results, metadata = self.search_engine.search(
            query=query,
            top_k=top_k,
            use_rerank=use_rerank,
            filters=filters
        )
        
        # Format results
        formatted_results = [
            SearchResult(
                content=result['content'],
                score=result['score'],
                metadata=result.get('metadata', {}),
                doc_id=result['doc_id']
            )
            for result in results
        ]
        
        return {
            'query': query,
            'results': formatted_results,
            'total_results': len(formatted_results),
            'bm25_count': metadata['bm25_count'],
            'vector_count': metadata['vector_count'],
            'reranked': metadata['reranked'],
            'processing_time_ms': metadata['processing_time_ms']
        }
    
    def index_documents(
        self,
        documents: List[Dict[str, Any]],
        do_chunking: bool = True
    ) -> Dict[str, Any]:
        """Index documents.
        
        Args:
            documents: List of documents to index
            do_chunking: Whether to chunk documents
            
        Returns:
            Indexing results
        """
        try:
            logger.info(f"Indexing {len(documents)} documents")
            
            # Process documents
            processed_docs = self.doc_processor.prepare_for_indexing(
                documents,
                do_chunking=do_chunking
            )
            
            # Index in search engine
            self.search_engine.index_documents(processed_docs)
            
            # Save indices
            self.search_engine.save_indices()
            
            logger.info(f"Successfully indexed {len(processed_docs)} document chunks")
            
            return {
                'success': True,
                'documents_indexed': len(processed_docs),
                'message': f'Successfully indexed {len(processed_docs)} documents',
                'errors': []
            }
        
        except Exception as e:
            logger.error(f"Error indexing documents: {e}")
            return {
                'success': False,
                'documents_indexed': 0,
                'message': f'Error indexing documents: {str(e)}',
                'errors': [str(e)]
            }
    
    def index_from_directory(
        self,
        directory: str,
        extensions: List[str] = None,
        do_chunking: bool = True
    ) -> Dict[str, Any]:
        """Index documents from a directory.
        
        Args:
            directory: Path to directory
            extensions: File extensions to process
            do_chunking: Whether to chunk documents
            
        Returns:
            Indexing results
        """
        try:
            # Load documents from directory
            documents = self.doc_processor.load_from_directory(
                directory,
                extensions=extensions
            )
            
            if not documents:
                return {
                    'success': False,
                    'documents_indexed': 0,
                    'message': f'No documents found in {directory}',
                    'errors': ['No valid documents found']
                }
            
            # Index documents
            return self.index_documents(documents, do_chunking=do_chunking)
        
        except Exception as e:
            logger.error(f"Error indexing from directory: {e}")
            return {
                'success': False,
                'documents_indexed': 0,
                'message': f'Error: {str(e)}',
                'errors': [str(e)]
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get search engine statistics.
        
        Returns:
            Statistics dictionary
        """
        return self.search_engine.get_stats()
