"""Initialize utils package."""
from app.utils.document_processor import DocumentProcessor
from app.utils.logger import setup_logging

__all__ = [
    "DocumentProcessor",
    "setup_logging",
]
