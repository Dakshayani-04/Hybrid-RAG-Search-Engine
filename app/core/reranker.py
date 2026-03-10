"""Re-ranking implementation using cross-encoder models."""
from typing import List, Tuple, Dict, Any
from loguru import logger

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    CrossEncoder = None
    logger.warning("sentence-transformers CrossEncoder unavailable, using lexical rerank fallback")


class Reranker:
    """Re-rank search results using cross-encoder models."""
    
    def __init__(
        self, 
        model_name: str = "BAAI/bge-reranker-base",
        use_cohere: bool = False,
        cohere_api_key: str = None
    ):
        """Initialize re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model
            use_cohere: Whether to use Cohere re-ranking API
            cohere_api_key: Cohere API key (if using Cohere)
        """
        self.use_cohere = use_cohere
        self.use_local_cross_encoder = False
        
        if use_cohere:
            if not cohere_api_key:
                logger.warning("Cohere API key not provided, falling back to local model")
                self.use_cohere = False
            else:
                try:
                    import cohere
                    self.cohere_client = cohere.Client(cohere_api_key)
                    logger.info("Cohere re-ranker initialized")
                except ImportError:
                    logger.warning("Cohere package not installed, falling back to local model")
                    self.use_cohere = False
        
        if not self.use_cohere and CROSS_ENCODER_AVAILABLE:
            logger.info(f"Loading cross-encoder model: {model_name}")
            self.model = CrossEncoder(model_name, max_length=512)
            self.use_local_cross_encoder = True
            logger.info("Cross-encoder model loaded successfully")
        elif not self.use_cohere:
            self.model = None
            logger.info("Using lexical overlap reranker fallback")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]], 
        top_k: int = 5
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Re-rank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of documents to re-rank
            top_k: Number of top results to return
            
        Returns:
            List of (document, score) tuples, sorted by relevance
        """
        if not documents:
            return []
        
        if self.use_cohere:
            return self._rerank_cohere(query, documents, top_k)
        else:
            return self._rerank_local(query, documents, top_k)
    
    def _rerank_local(
        self, 
        query: str, 
        documents: List[Dict[str, Any]], 
        top_k: int
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Re-rank using local cross-encoder model.
        
        Args:
            query: Search query
            documents: List of documents to re-rank
            top_k: Number of top results to return
            
        Returns:
            List of (document, score) tuples
        """
        if self.use_local_cross_encoder and self.model is not None:
            # Prepare query-document pairs
            pairs = [[query, doc['content']] for doc in documents]
            # Get scores from cross-encoder
            scores = self.model.predict(pairs, show_progress_bar=False)
        else:
            # Fallback lexical score based on query token overlap ratio.
            q_tokens = set(query.lower().split())
            scores = []
            for doc in documents:
                d_tokens = set(doc.get('content', '').lower().split())
                if not q_tokens:
                    scores.append(0.0)
                    continue
                overlap = len(q_tokens.intersection(d_tokens))
                scores.append(overlap / max(len(q_tokens), 1))
        
        # Sort by score
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k
        results = [(doc, float(score)) for doc, score in scored_docs[:top_k]]
        
        logger.info(f"Re-ranked {len(documents)} documents, returning top {len(results)}")
        return results
    
    def _rerank_cohere(
        self, 
        query: str, 
        documents: List[Dict[str, Any]], 
        top_k: int
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Re-rank using Cohere API.
        
        Args:
            query: Search query
            documents: List of documents to re-rank
            top_k: Number of top results to return
            
        Returns:
            List of (document, score) tuples
        """
        try:
            # Prepare documents for Cohere
            doc_texts = [doc['content'] for doc in documents]
            
            # Call Cohere re-rank API
            results = self.cohere_client.rerank(
                query=query,
                documents=doc_texts,
                top_n=top_k,
                model='rerank-english-v2.0'
            )
            
            # Map back to original documents
            reranked = []
            for result in results.results:
                doc = documents[result.index]
                score = result.relevance_score
                reranked.append((doc, score))
            
            logger.info(f"Cohere re-ranked {len(documents)} documents, returning top {len(reranked)}")
            return reranked
        
        except Exception as e:
            logger.error(f"Error in Cohere re-ranking: {e}")
            # Fallback to local re-ranking
            logger.info("Falling back to local re-ranking")
            return self._rerank_local(query, documents, top_k)
    
    def batch_rerank(
        self,
        queries: List[str],
        documents_list: List[List[Dict[str, Any]]],
        top_k: int = 5
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        """Re-rank multiple query-document sets.
        
        Args:
            queries: List of queries
            documents_list: List of document lists (one per query)
            top_k: Number of top results per query
            
        Returns:
            List of re-ranked results for each query
        """
        results = []
        for query, documents in zip(queries, documents_list):
            results.append(self.rerank(query, documents, top_k))
        return results
