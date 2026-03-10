"""BM25 keyword-based search implementation."""
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi
import numpy as np
from loguru import logger


class BM25Searcher:
    """BM25 keyword search engine."""
    
    def __init__(self, index_dir: str = "data/index"):
        """Initialize BM25 searcher.
        
        Args:
            index_dir: Directory to store BM25 index
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.bm25: BM25Okapi = None
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
        
    def tokenize(self, text: str) -> List[str]:
        """Simple tokenization (can be enhanced with better NLP).
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        return text.lower().split()
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents for BM25 search.
        
        Args:
            documents: List of documents with 'content', 'doc_id', and 'metadata'
        """
        logger.info(f"Indexing {len(documents)} documents for BM25 search")
        
        self.documents = documents
        self.tokenized_corpus = [
            self.tokenize(doc['content']) 
            for doc in documents
        ]
        
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info("BM25 index created successfully")
    
    def search(
        self, 
        query: str, 
        top_k: int = 10,
        filters: Dict[str, Any] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search documents using BM25.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            filters: Optional metadata filters
            
        Returns:
            List of (document, score) tuples
        """
        if self.bm25 is None or not self.documents:
            logger.warning("BM25 index is empty")
            return []
        
        # Tokenize query
        tokenized_query = self.tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Apply filters if provided
        if filters:
            filtered_indices = []
            for idx, doc in enumerate(self.documents):
                if self._match_filters(doc.get('metadata', {}), filters):
                    filtered_indices.append(idx)
            
            if filtered_indices:
                filtered_scores = [(idx, scores[idx]) for idx in filtered_indices]
                top_indices = sorted(filtered_scores, key=lambda x: x[1], reverse=True)[:top_k]
            else:
                top_indices = []
        else:
            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]
            top_indices = [(idx, scores[idx]) for idx in top_indices]
        
        # Return documents with scores
        results = []
        for idx, score in top_indices:
            if score > 0:  # Only return documents with positive scores
                results.append((self.documents[idx], float(score)))
        
        logger.info(f"BM25 search returned {len(results)} results for query: {query[:50]}...")
        return results
    
    def _match_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches filters.
        
        Args:
            metadata: Document metadata
            filters: Filter criteria
            
        Returns:
            True if metadata matches all filters
        """
        for key, value in filters.items():
            if metadata.get(key) != value:
                return False
        return True
    
    def save_index(self, filename: str = "bm25_index.pkl") -> None:
        """Save BM25 index to disk.
        
        Args:
            filename: Name of the index file
        """
        index_path = self.index_dir / filename
        with open(index_path, 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'documents': self.documents,
                'tokenized_corpus': self.tokenized_corpus
            }, f)
        logger.info(f"BM25 index saved to {index_path}")
    
    def load_index(self, filename: str = "bm25_index.pkl") -> bool:
        """Load BM25 index from disk.
        
        Args:
            filename: Name of the index file
            
        Returns:
            True if index was loaded successfully
        """
        index_path = self.index_dir / filename
        if not index_path.exists():
            logger.warning(f"BM25 index file not found: {index_path}")
            return False
        
        try:
            with open(index_path, 'rb') as f:
                data = pickle.load(f)
                self.bm25 = data['bm25']
                self.documents = data['documents']
                self.tokenized_corpus = data['tokenized_corpus']
            logger.info(f"BM25 index loaded from {index_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading BM25 index: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the BM25 index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            'num_documents': len(self.documents),
            'avg_doc_length': np.mean([len(tokens) for tokens in self.tokenized_corpus]) if self.tokenized_corpus else 0,
            'index_type': 'BM25'
        }
