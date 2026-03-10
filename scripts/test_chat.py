"""Script to test the RAG chat functionality."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import uuid
from loguru import logger
from app.core.hybrid_search import HybridSearchEngine
from app.services.rag_service import RAGService
from app.utils.logger import setup_logging
from app.config import settings


def print_response(response):
    """Print chat response in a formatted way."""
    print("\n" + "=" * 80)
    print("AI Response")
    print("=" * 80)
    print(f"\n{response['answer']}\n")
    print("=" * 80)
    print(f"Sources ({len(response['sources'])} documents):")
    print("-" * 80)
    
    for i, source in enumerate(response['sources'], 1):
        content = source['content'][:150].replace('\n', ' ')
        print(f"{i}. {content}...")
        print(f"   Source: {source.get('metadata', {}).get('source', 'Unknown')}")
        print(f"   Score: {source['score']:.4f}")
    
    print("=" * 80)
    print(f"Processing time: {response.get('search_metadata', {}).get('processing_time_ms', 0):.2f}ms")
    print("=" * 80)


def main():
    """Main function to test RAG chat."""
    # Setup logging
    setup_logging(log_level="INFO")
    
    logger.info("Initializing RAG service...")
    
    # Initialize search engine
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
    
    # Initialize RAG service
    rag_service = RAGService(
        search_engine=search_engine,
        llm_model=settings.llm_model,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens
    )
    
    logger.info("RAG service initialized successfully!")
    
    # Interactive chat loop
    conversation_id = str(uuid.uuid4())
    
    print("\n" + "=" * 80)
    print("Hybrid RAG Search Engine - Interactive Chat")
    print("=" * 80)
    print("Ask questions and get AI-powered answers based on your documents")
    print("Commands: 'quit' to exit, 'new' for new conversation, 'history' for history")
    print("=" * 80)
    
    while True:
        try:
            query = input("\nYou: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if query.lower() == 'new':
                conversation_id = str(uuid.uuid4())
                print("\n✓ Started new conversation")
                continue
            
            if query.lower() == 'history':
                history = rag_service.get_conversation_history(conversation_id)
                print(f"\nConversation history ({len(history)} exchanges):")
                for i, exchange in enumerate(history, 1):
                    print(f"\n{i}. Q: {exchange['query'][:100]}...")
                    print(f"   A: {exchange['answer'][:100]}...")
                continue
            
            if not query:
                continue
            
            # Generate answer
            logger.info(f"Generating answer for: {query}")
            response = rag_service.generate_answer(
                query=query,
                top_k=5,
                conversation_id=conversation_id,
                use_rerank=True
            )
            
            # Print response
            print_response(response)
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Chat error: {e}")
            print(f"\nError: {e}")
    
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
