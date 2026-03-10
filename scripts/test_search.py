"""Script to test the hybrid search engine."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import json
from loguru import logger
from app.core.hybrid_search import HybridSearchEngine
from app.utils.logger import setup_logging
from app.config import settings


def print_results(results, metadata):
    """Print search results in a formatted way."""
    print("\n" + "=" * 80)
    print(f"Search Results ({len(results)} documents)")
    print("=" * 80)
    
    for i, result in enumerate(results, 1):
        print(f"\n[Result {i}] (Score: {result['score']:.4f})")
        print("-" * 80)
        print(f"Content: {result['content'][:200]}...")
        print(f"Source: {result.get('metadata', {}).get('source', 'Unknown')}")
    
    print("\n" + "=" * 80)
    print("Metadata:")
    print(f"  BM25 results: {metadata['bm25_count']}")
    print(f"  Vector results: {metadata['vector_count']}")
    print(f"  Merged results: {metadata['merged_count']}")
    print(f"  Re-ranked: {metadata['reranked']}")
    print(f"  Processing time: {metadata['processing_time_ms']:.2f}ms")
    print("=" * 80)


def main():
    """Main function to test search."""
    # Setup logging
    setup_logging(log_level="INFO")
    
    logger.info("Loading search engine...")
    search_engine = HybridSearchEngine(
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
        embedding_model=settings.embedding_model,
        rerank_model=settings.rerank_model,
        index_dir=settings.index_dir
    )
    
    # Load indices
    if not search_engine.load_indices():
        logger.error("Failed to load indices. Please run index_documents.py first")
        return
    
    logger.info("Search engine loaded successfully!")
    
    # Get statistics
    stats = search_engine.get_stats()
    logger.info(f"Indexed documents: {stats['bm25']['num_documents']}")
    
    # Interactive search loop
    print("\n" + "=" * 80)
    print("Hybrid RAG Search Engine - Interactive Test")
    print("=" * 80)
    print("Enter your search queries (or 'quit' to exit)")
    print("=" * 80)
    
    while True:
        try:
            query = input("\nQuery: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            # Perform search
            logger.info(f"Searching for: {query}")
            results, metadata = search_engine.search(
                query=query,
                top_k=5,
                use_rerank=True
            )
            
            # Print results
            print_results(results, metadata)
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Search error: {e}")
    
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
