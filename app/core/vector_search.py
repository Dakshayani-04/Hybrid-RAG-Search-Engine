"""Vector-based semantic search implementation."""
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None
    logger.warning("sentence-transformers not available, falling back to TF-IDF vectors")

from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available, using numpy for vector search")


class VectorSearcher:
    """Vector-based semantic search using embeddings."""
    
    def __init__(
        self, 
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_dir: str = "data/index",
        use_faiss: bool = True
    ):
        """Initialize vector searcher.
        
        Args:
            model_name: Name of the sentence transformer model
            index_dir: Directory to store vector index
            use_faiss: Whether to use FAISS for similarity search
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.index = None
        self.vectorizer: Optional[TfidfVectorizer] = None

        if SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.info(f"Loading embedding model: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self.backend = "sentence-transformers"
        else:
            self.model = None
            self.embedding_dim = 0
            self.backend = "tfidf"
            # FAISS is used only for dense embeddings.
            self.use_faiss = False
            logger.info("Using TF-IDF fallback backend for vector search")
        
        if self.use_faiss:
            logger.info("FAISS enabled for vector search")
        else:
            logger.info("Using numpy for vector search")
    
    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Index documents by creating embeddings.
        
        Args:
            documents: List of documents with 'content', 'doc_id', and 'metadata'
        """
        logger.info(f"Creating embeddings for {len(documents)} documents")
        
        self.documents = documents
        texts = [doc['content'] for doc in documents]

        if self.backend == "sentence-transformers":
            # Create dense normalized embeddings.
            self.embeddings = self.model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            self.embedding_dim = int(self.embeddings.shape[1])
        else:
            # TF-IDF vectors are l2-normalized by default, enabling cosine similarity via dot product.
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
            matrix = self.vectorizer.fit_transform(texts)
            self.embeddings = matrix.astype(np.float32).toarray()
            self.embedding_dim = int(self.embeddings.shape[1]) if self.embeddings.size else 0
        
        # Create FAISS index if available
        if self.use_faiss and self.backend == "sentence-transformers":
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine similarity)
            self.index.add(self.embeddings)
            logger.info(f"FAISS index created with {self.index.ntotal} vectors")
        else:
            logger.info("Embeddings stored in numpy array")
    
    def search(
        self, 
        query: str, 
        top_k: int = 10,
        filters: Dict[str, Any] = None
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Search documents using vector similarity.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            filters: Optional metadata filters
            
        Returns:
            List of (document, score) tuples
        """
        if self.embeddings is None or not self.documents:
            logger.warning("Vector index is empty")
            return []
        
        # Encode query
        if self.backend == "sentence-transformers":
            query_embedding = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True
            )
        else:
            if self.vectorizer is None:
                logger.warning("TF-IDF vectorizer is not initialized")
                return []
            query_embedding = self.vectorizer.transform([query]).astype(np.float32).toarray()
        
        # Search
        if self.use_faiss and self.index is not None and self.backend == "sentence-transformers":
            # Use FAISS for efficient search
            scores, indices = self.index.search(query_embedding, min(top_k * 2, len(self.documents)))
            scores = scores[0]
            indices = indices[0]
        else:
            # Use numpy for similarity search
            similarities = np.dot(self.embeddings, query_embedding.T).flatten()
            indices = np.argsort(similarities)[::-1][:top_k * 2]
            scores = similarities[indices]
        
        # Apply filters if provided
        results = []
        for idx, score in zip(indices, scores):
            if idx >= len(self.documents):
                continue
                
            doc = self.documents[idx]
            
            # Apply filters
            if filters and not self._match_filters(doc.get('metadata', {}), filters):
                continue
            
            results.append((doc, float(score)))
            
            if len(results) >= top_k:
                break
        
        logger.info(f"Vector search returned {len(results)} results for query: {query[:50]}...")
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
    
    def save_index(self, filename: str = "vector_index") -> None:
        """Save vector index to disk.
        
        Args:
            filename: Base name for index files
        """
        # Save documents and embeddings
        data_path = self.index_dir / f"{filename}.pkl"
        with open(data_path, 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'embeddings': self.embeddings,
                'backend': self.backend,
                'model_name': self.model_name,
                'vectorizer': self.vectorizer
            }, f)
        
        # Save FAISS index if available
        if self.use_faiss and self.index is not None:
            index_path = self.index_dir / f"{filename}.faiss"
            faiss.write_index(self.index, str(index_path))
            logger.info(f"FAISS index saved to {index_path}")
        
        logger.info(f"Vector index saved to {data_path}")
    
    def load_index(self, filename: str = "vector_index") -> bool:
        """Load vector index from disk.
        
        Args:
            filename: Base name for index files
            
        Returns:
            True if index was loaded successfully
        """
        data_path = self.index_dir / f"{filename}.pkl"
        if not data_path.exists():
            logger.warning(f"Vector index file not found: {data_path}")
            return False
        
        try:
            # Load documents and embeddings
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
                self.documents = data['documents']
                self.embeddings = data['embeddings']
                self.backend = data.get('backend', self.backend)
                self.model_name = data.get('model_name', self.model_name)
                self.vectorizer = data.get('vectorizer')
            
            # Load FAISS index if available
            if self.use_faiss and self.backend == "sentence-transformers":
                index_path = self.index_dir / f"{filename}.faiss"
                if index_path.exists():
                    self.index = faiss.read_index(str(index_path))
                    logger.info(f"FAISS index loaded from {index_path}")
            
            logger.info(f"Vector index loaded from {data_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading vector index: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            'num_documents': len(self.documents),
            'embedding_dim': self.embedding_dim,
            'model': self.model_name,
            'backend': self.backend,
            'index_type': 'FAISS' if self.use_faiss else 'numpy',
            'use_faiss': self.use_faiss
        }
