"""Document processing utilities."""
import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger


class DocumentProcessor:
    """Process and prepare documents for indexing."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100
    ):
        """Initialize document processor.
        
        Args:
            chunk_size: Maximum size of text chunks (in characters)
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size (discard smaller chunks)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def load_from_directory(
        self,
        directory: str,
        extensions: List[str] = None
    ) -> List[Dict[str, Any]]:
        """Load documents from a directory.
        
        Args:
            directory: Path to directory containing documents
            extensions: List of file extensions to process (e.g., ['.txt', '.md'])
            
        Returns:
            List of document dictionaries
        """
        extensions = extensions or ['.txt', '.md', '.pdf']
        documents = []
        
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.warning(f"Directory not found: {directory}")
            return documents
        
        logger.info(f"Loading documents from {directory}")
        
        for file_path in dir_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in extensions:
                try:
                    doc = self.load_file(str(file_path))
                    if doc:
                        documents.append(doc)
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        logger.info(f"Loaded {len(documents)} documents from {directory}")
        return documents
    
    def load_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Load a single file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Document dictionary or None if failed
        """
        path = Path(file_path)
        
        if not path.exists():
            logger.warning(f"File not found: {file_path}")
            return None
        
        try:
            # Read file based on extension
            if path.suffix.lower() == '.pdf':
                content = self._load_pdf(file_path)
            else:
                # Text-based files
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
            
            if not content or len(content) < self.min_chunk_size:
                logger.warning(f"File content too short or empty: {file_path}")
                return None
            
            # Create document
            doc_id = self._generate_doc_id(file_path)
            metadata = {
                'source': str(path),
                'filename': path.name,
                'extension': path.suffix,
                'size': path.stat().st_size
            }
            
            return {
                'doc_id': doc_id,
                'content': content,
                'metadata': metadata
            }
        
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            return None
    
    def _load_pdf(self, file_path: str) -> str:
        """Load PDF file content.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Extracted text content
        """
        try:
            import PyPDF2
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except ImportError:
            logger.warning("PyPDF2 not installed, cannot load PDF files")
            return ""
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            return ""
    
    def chunk_documents(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Split documents into chunks for better retrieval.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents
        """
        chunked_docs = []
        
        logger.info(f"Chunking {len(documents)} documents")
        
        for doc in documents:
            content = doc['content']
            
            # If document is small enough, don't chunk
            if len(content) <= self.chunk_size:
                chunked_docs.append(doc)
                continue
            
            # Create chunks
            chunks = self._create_chunks(content)
            
            for i, chunk in enumerate(chunks):
                if len(chunk) < self.min_chunk_size:
                    continue
                
                chunk_doc = {
                    'doc_id': f"{doc['doc_id']}_chunk_{i}",
                    'content': chunk,
                    'metadata': {
                        **doc['metadata'],
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'parent_doc_id': doc['doc_id']
                    }
                }
                chunked_docs.append(chunk_doc)
        
        logger.info(f"Created {len(chunked_docs)} chunks from {len(documents)} documents")
        return chunked_docs
    
    def _create_chunks(self, text: str) -> List[str]:
        """Create overlapping chunks from text.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence ending
                for delimiter in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
                    last_delimiter = text[start:end].rfind(delimiter)
                    if last_delimiter > self.chunk_size * 0.5:  # At least 50% of chunk size
                        end = start + last_delimiter + len(delimiter)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start forward with overlap
            start = end - self.chunk_overlap
        
        return chunks
    
    def _generate_doc_id(self, source: str) -> str:
        """Generate unique document ID from source.
        
        Args:
            source: Source identifier (e.g., file path)
            
        Returns:
            Unique document ID
        """
        return hashlib.md5(source.encode()).hexdigest()
    
    def prepare_for_indexing(
        self,
        documents: List[Dict[str, Any]],
        do_chunking: bool = True
    ) -> List[Dict[str, Any]]:
        """Prepare documents for indexing.
        
        Args:
            documents: Raw documents
            do_chunking: Whether to chunk documents
            
        Returns:
            Processed documents ready for indexing
        """
        if do_chunking:
            documents = self.chunk_documents(documents)
        
        # Ensure all documents have required fields
        processed = []
        for doc in documents:
            if 'doc_id' not in doc:
                doc['doc_id'] = self._generate_doc_id(doc.get('content', ''))
            if 'metadata' not in doc:
                doc['metadata'] = {}
            if 'content' in doc and doc['content']:
                processed.append(doc)
        
        return processed
