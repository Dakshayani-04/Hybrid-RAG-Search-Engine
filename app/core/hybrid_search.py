"""Hybrid search combining BM25 and vector search with re-ranking."""
import time
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from app.core.bm25_search import BM25Searcher
from app.core.vector_search import VectorSearcher
from app.core.reranker import Reranker
from app.config import settings


class HybridSearchEngine:
    """Hybrid search engine combining BM25, vector search, and re-ranking."""
    
    def __init__(
        self,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
        embedding_model: str = None,
        rerank_model: str = None,
        index_dir: str = None
    ):
        """Initialize hybrid search engine.
        
        Args:
            bm25_weight: Weight for BM25 scores (0-1)
            vector_weight: Weight for vector scores (0-1)
            embedding_model: Name of embedding model
            rerank_model: Name of re-ranking model
            index_dir: Directory for storing indices
        """
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        
        # Normalize weights
        total = self.bm25_weight + self.vector_weight
        self.bm25_weight /= total
        self.vector_weight /= total
        
        # Initialize components
        index_dir = index_dir or settings.index_dir
        embedding_model = embedding_model or settings.embedding_model
        rerank_model = rerank_model or settings.rerank_model
        
        logger.info("Initializing Hybrid Search Engine")
        self.bm25_searcher = BM25Searcher(index_dir=index_dir)
        self.vector_searcher = VectorSearcher(
            model_name=embedding_model,
            index_dir=index_dir
        )
        self.reranker = Reranker(
            model_name=rerank_model,
            use_cohere=bool(settings.cohere_api_key),
            cohere_api_key=settings.cohere_api_key
        )
        
        logger.info(
            f"Hybrid search initialized with weights - "
            f"BM25: {self.bm25_weight:.2f}, Vector: {self.vector_weight:.2f}"
        )
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents in both BM25 and vector indices.
        
        Args:
            documents: List of documents with 'content', 'doc_id', and 'metadata'
        """
        logger.info(f"Indexing {len(documents)} documents in hybrid search")
        
        # Index in BM25
        self.bm25_searcher.index_documents(documents)
        
        # Index in vector store
        self.vector_searcher.index_documents(documents)
        
        logger.info("Hybrid indexing completed")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        top_k_bm25: Optional[int] = None,
        top_k_vector: Optional[int] = None,
        use_rerank: bool = True,
        filters: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Perform hybrid search.
        
        Args:
            query: Search query
            top_k: Final number of results to return
            top_k_bm25: Number of BM25 results to retrieve (default: top_k * 2)
            top_k_vector: Number of vector results to retrieve (default: top_k * 2)
            use_rerank: Whether to apply re-ranking
            filters: Optional metadata filters
            
        Returns:
            Tuple of (results, metadata)
            - results: List of documents with scores
            - metadata: Search metadata (timing, counts, etc.)
        """
        start_time = time.time()
        
        top_k_bm25 = top_k_bm25 or settings.top_k_bm25
        top_k_vector = top_k_vector or settings.top_k_vector
        
        logger.info(f"Hybrid search for query: {query[:100]}...")
        
        # 1. BM25 Search
        bm25_results = self.bm25_searcher.search(query, top_k=top_k_bm25, filters=filters)
        logger.info(f"BM25 returned {len(bm25_results)} results")
        
        # 2. Vector Search
        vector_results = self.vector_searcher.search(query, top_k=top_k_vector, filters=filters)
        logger.info(f"Vector search returned {len(vector_results)} results")
        
        # 3. Merge and normalize scores
        merged_results = self._merge_results(bm25_results, vector_results)
        logger.info(f"Merged to {len(merged_results)} unique results")
        
        # 4. Re-rank if requested
        if use_rerank and merged_results:
            documents = [doc for doc, _ in merged_results]
            reranked = self.reranker.rerank(query, documents, top_k=top_k)
            final_results = [
                {
                    **doc,
                    'score': score,
                    'reranked': True
                }
                for doc, score in reranked
            ]
        else:
            # Just take top-k from merged results
            final_results = [
                {
                    **doc,
                    'score': score,
                    'reranked': False
                }
                for doc, score in sorted(merged_results, key=lambda x: x[1], reverse=True)[:top_k]
            ]
        
        # 5. Prepare metadata
        processing_time = (time.time() - start_time) * 1000  # milliseconds
        metadata = {
            'bm25_count': len(bm25_results),
            'vector_count': len(vector_results),
            'merged_count': len(merged_results),
            'final_count': len(final_results),
            'reranked': use_rerank,
            'processing_time_ms': processing_time
        }
        
        logger.info(
            f"Hybrid search completed in {processing_time:.2f}ms, "
            f"returning {len(final_results)} results"
        )
        
        return final_results, metadata
    
    def _merge_results(
        self,
        bm25_results: List[Tuple[Dict[str, Any], float]],
        vector_results: List[Tuple[Dict[str, Any], float]]
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Merge and deduplicate results from BM25 and vector search.
        
        Args:
            bm25_results: Results from BM25 search
            vector_results: Results from vector search
            
        Returns:
            Merged and deduplicated results with combined scores
        """
        # Normalize scores to [0, 1] range
        bm25_scores = [score for _, score in bm25_results]
        vector_scores = [score for _, score in vector_results]
        
        bm25_max = max(bm25_scores) if bm25_scores else 1.0
        vector_max = max(vector_scores) if vector_scores else 1.0
        
        # Use min-max normalization
        bm25_min = min(bm25_scores) if bm25_scores else 0.0
        vector_min = min(vector_scores) if vector_scores else 0.0
        
        def normalize(score, min_s, max_s):
            if max_s == min_s:
                return 1.0 if score > 0 else 0.0
            return (score - min_s) / (max_s - min_s)
        
        # Build score dictionary by doc_id
        doc_scores: Dict[str, Tuple[Dict[str, Any], float, float]] = {}
        
        # Add BM25 results
        for doc, score in bm25_results:
            doc_id = doc['doc_id']
            norm_score = normalize(score, bm25_min, bm25_max)
            doc_scores[doc_id] = (doc, norm_score, 0.0)
        
        # Add/update vector results
        for doc, score in vector_results:
            doc_id = doc['doc_id']
            norm_score = normalize(score, vector_min, vector_max)
            
            if doc_id in doc_scores:
                # Document found in both - update vector score
                existing_doc, bm25_score, _ = doc_scores[doc_id]
                doc_scores[doc_id] = (existing_doc, bm25_score, norm_score)
            else:
                # New document from vector search
                doc_scores[doc_id] = (doc, 0.0, norm_score)
        
        # Combine scores with weights
        merged = []
        for doc_id, (doc, bm25_score, vector_score) in doc_scores.items():
            combined_score = (
                self.bm25_weight * bm25_score + 
                self.vector_weight * vector_score
            )
            merged.append((doc, combined_score))
        
        # Sort by combined score
        merged.sort(key=lambda x: x[1], reverse=True)
        
        return merged
    
    def save_indices(self) -> None:
        """Save all indices to disk."""
        logger.info("Saving hybrid search indices")
        self.bm25_searcher.save_index()
        self.vector_searcher.save_index()
        logger.info("All indices saved successfully")
    
    def load_indices(self) -> bool:
        """Load all indices from disk.
        
        Returns:
            True if all indices loaded successfully
        """
        logger.info("Loading hybrid search indices")
        bm25_loaded = self.bm25_searcher.load_index()
        vector_loaded = self.vector_searcher.load_index()
        
        if bm25_loaded and vector_loaded:
            logger.info("All indices loaded successfully")
            return True
        else:
            logger.warning("Some indices failed to load")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the hybrid search engine.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'bm25': self.bm25_searcher.get_stats(),
            'vector': self.vector_searcher.get_stats(),
            'weights': {
                'bm25_weight': self.bm25_weight,
                'vector_weight': self.vector_weight
            }
        }
