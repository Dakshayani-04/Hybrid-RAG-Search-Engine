"""Script to index documents from a directory."""
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from loguru import logger
from app.core.hybrid_search import HybridSearchEngine
from app.utils.document_processor import DocumentProcessor
from app.utils.logger import setup_logging
from app.config import settings


def main():
    """Main function to index documents."""
    parser = argparse.ArgumentParser(description="Index documents for hybrid search")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/documents",
        help="Directory containing documents to index"
    )
    parser.add_argument(
        "--extensions",
        type=str,
        nargs="+",
        default=[".txt", ".md"],
        help="File extensions to process"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Chunk size for document splitting"
    )
    parser.add_argument(
        "--no-chunking",
        action="store_true",
        help="Disable document chunking"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    logger.info("=" * 60)
    logger.info("Hybrid RAG Search Engine - Document Indexing")
    logger.info("=" * 60)
    
    # Initialize components
    logger.info("Initializing search engine...")
    search_engine = HybridSearchEngine(
        bm25_weight=settings.bm25_weight,
        vector_weight=settings.vector_weight,
        embedding_model=settings.embedding_model,
        rerank_model=settings.rerank_model,
        index_dir=settings.index_dir
    )
    
    doc_processor = DocumentProcessor(
        chunk_size=args.chunk_size,
        chunk_overlap=50,
        min_chunk_size=100
    )
    
    # Load documents
    logger.info(f"Loading documents from: {args.data_dir}")
    documents = doc_processor.load_from_directory(
        directory=args.data_dir,
        extensions=args.extensions
    )
    
    if not documents:
        logger.error(f"No documents found in {args.data_dir}")
        logger.info("Please add documents to the directory and try again")
        return
    
    logger.info(f"Loaded {len(documents)} documents")
    
    # Process documents
    logger.info("Processing documents...")
    processed_docs = doc_processor.prepare_for_indexing(
        documents,
        do_chunking=not args.no_chunking
    )
    
    logger.info(f"Prepared {len(processed_docs)} document chunks for indexing")
    
    # Index documents
    logger.info("Indexing documents (this may take a while)...")
    search_engine.index_documents(processed_docs)
    
    # Save indices
    logger.info("Saving indices to disk...")
    search_engine.save_indices()
    
    # Print statistics
    stats = search_engine.get_stats()
    logger.info("=" * 60)
    logger.info("Indexing Complete!")
    logger.info("=" * 60)
    logger.info(f"Total documents indexed: {stats['bm25']['num_documents']}")
    logger.info(f"Embedding model: {stats['vector']['model']}")
    logger.info(f"Index type: {stats['vector']['index_type']}")
    logger.info("=" * 60)
    logger.info("You can now start the server with: python main.py")


if __name__ == "__main__":
    main()
