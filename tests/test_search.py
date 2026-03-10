"""Unit tests for hybrid search engine."""
import pytest
from app.core.bm25_search import BM25Searcher
from app.core.vector_search import VectorSearcher
from app.core.hybrid_search import HybridSearchEngine


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        {
            "doc_id": "doc1",
            "content": "Machine learning is a subset of artificial intelligence that focuses on algorithms.",
            "metadata": {"source": "test1.txt"}
        },
        {
            "doc_id": "doc2",
            "content": "Deep learning uses neural networks with multiple layers to learn representations.",
            "metadata": {"source": "test2.txt"}
        },
        {
            "doc_id": "doc3",
            "content": "Natural language processing enables computers to understand human language.",
            "metadata": {"source": "test3.txt"}
        }
    ]


def test_bm25_search(sample_documents, tmp_path):
    """Test BM25 search functionality."""
    searcher = BM25Searcher(index_dir=str(tmp_path))
    searcher.index_documents(sample_documents)
    
    results = searcher.search("machine learning", top_k=2)
    
    assert len(results) > 0
    assert results[0][1] > 0  # Score should be positive
    assert "doc_id" in results[0][0]


def test_vector_search(sample_documents, tmp_path):
    """Test vector search functionality."""
    searcher = VectorSearcher(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        index_dir=str(tmp_path),
        use_faiss=False  # Use numpy for testing
    )
    searcher.index_documents(sample_documents)
    
    results = searcher.search("artificial intelligence", top_k=2)
    
    assert len(results) > 0
    assert 0 <= results[0][1] <= 1  # Cosine similarity score
    assert "doc_id" in results[0][0]


def test_hybrid_search(sample_documents, tmp_path):
    """Test hybrid search functionality."""
    engine = HybridSearchEngine(
        bm25_weight=0.3,
        vector_weight=0.7,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_dir=str(tmp_path)
    )
    engine.index_documents(sample_documents)
    
    results, metadata = engine.search(
        query="deep learning neural networks",
        top_k=2,
        use_rerank=False  # Skip re-ranking for faster tests
    )
    
    assert len(results) > 0
    assert "score" in results[0]
    assert metadata["bm25_count"] >= 0
    assert metadata["vector_count"] >= 0


def test_save_load_indices(sample_documents, tmp_path):
    """Test saving and loading indices."""
    engine = HybridSearchEngine(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_dir=str(tmp_path)
    )
    engine.index_documents(sample_documents)
    engine.save_indices()
    
    # Create new engine and load indices
    new_engine = HybridSearchEngine(
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_dir=str(tmp_path)
    )
    loaded = new_engine.load_indices()
    
    assert loaded is True
    
    # Test search works with loaded indices
    results, _ = new_engine.search("machine learning", top_k=1, use_rerank=False)
    assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
