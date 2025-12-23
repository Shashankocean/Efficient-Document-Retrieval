"""
Document Processor Module
Handles document loading, parsing, and chunking for RAG system
Supports PDF, TXT, DOCX, and Markdown formats
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import uuid
from datetime import datetime
import re

logger = logging.getLogger(__name__)


class DocumentChunk:
    """Represents a document chunk with metadata"""
    
    def __init__(
        self,
        content: str,
        source_file: str,
        chunk_index: int,
        chunk_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        self.content = content
        self.source_file = source_file
        self.chunk_index = chunk_index
        self.chunk_id = chunk_id or str(uuid.uuid4())
        self.metadata = metadata or {}
        self.created_at = datetime.now()
    
    def to_dict(self) -> Dict:
        """Convert chunk to dictionary"""
        return {
            'id': self.chunk_id,
            'chunk': self.content,
            'source': self.source_file,
            'chunk_index': self.chunk_index,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat()
        }


class DocumentProcessor:
    """
    Main document processor class
    Handles multiple file formats and chunking strategies
    """
    
    # Supported file extensions
    SUPPORTED_FORMATS = {
        '.pdf': '_process_pdf',
        '.txt': '_process_text',
        '.docx': '_process_docx',
        '.md': '_process_markdown'
    }
    
    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        preserve_formatting: bool = False
    ):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of each chunk in characters
            overlap: Character overlap between consecutive chunks
            preserve_formatting: Whether to preserve document formatting
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.preserve_formatting = preserve_formatting
        
        # Validate parameters
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        if overlap < 0:
            raise ValueError("overlap cannot be negative")
        
        logger.info(
            f"DocumentProcessor initialized: chunk_size={chunk_size}, overlap={overlap}"
        )
    
    def process_file(self, file_path: str) -> List[DocumentChunk]:
        """
        Process a single file and return document chunks
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of DocumentChunk objects
        """
        file_path = Path(file_path)
        
        # Validate file exists
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Get file extension
        file_ext = file_path.suffix.lower()
        
        # Check if format is supported
        if file_ext not in self.SUPPORTED_FORMATS:
            logger.error(f"Unsupported file format: {file_ext}")
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        try:
            # Get appropriate processor method
            processor_method = getattr(self, self.SUPPORTED_FORMATS[file_ext])
            
            # Extract text from file
            text = processor_method(file_path)
            
            # Chunk the text
            chunks = self._chunk_text(text, str(file_path))
            
            logger.info(
                f"Successfully processed {file_path}: {len(chunks)} chunks created"
            )
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            raise
    
    def process_directory(
        self,
        directory_path: str,
        recursive: bool = True
    ) -> List[DocumentChunk]:
        """
        Process all documents in a directory
        
        Args:
            directory_path: Path to directory
            recursive: Whether to process subdirectories
            
        Returns:
            Combined list of chunks from all files
        """
        directory = Path(directory_path)
        
        if not directory.is_dir():
            raise ValueError(f"Not a directory: {directory_path}")
        
        all_chunks = []
        pattern = "**/*" if recursive else "*"
        
        # Find all supported file formats
        for file_path in directory.glob(pattern):
            if file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    chunks = self.process_file(str(file_path))
                    all_chunks.extend(chunks)
                except Exception as e:
                    logger.warning(f"Skipped file {file_path}: {e}")
                    continue
        
        logger.info(f"Processed directory {directory_path}: {len(all_chunks)} total chunks")
        return all_chunks
    
    def process_text(self, text: str, source_name: str = "raw_text") -> List[DocumentChunk]:
        """
        Process raw text string
        
        Args:
            text: Raw text content
            source_name: Name for the source
            
        Returns:
            List of DocumentChunk objects
        """
        return self._chunk_text(text, source_name)
    
    def _process_text(self, file_path: Path) -> str:
        """Extract text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _process_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file"""
        try:
            import PyPDF2
        except ImportError:
            logger.error("PyPDF2 not installed. Install with: pip install PyPDF2")
            raise ImportError("PDF support requires PyPDF2")
        
        text = []
        
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                num_pages = len(pdf_reader.pages)
                
                for page_num in range(num_pages):
                    page = pdf_reader.pages[page_num]
                    text.append(page.extract_text())
            
            return "\n\n".join(text)
            
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            raise
    
    def _process_docx(self, file_path: Path) -> str:
        """Extract text from DOCX file"""
        try:
            from docx import Document
        except ImportError:
            logger.error("python-docx not installed. Install with: pip install python-docx")
            raise ImportError("DOCX support requires python-docx")
        
        try:
            doc = Document(file_path)
            
            # Extract paragraphs
            paragraphs = []
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            # Extract text from tables
            tables_text = []
            for table in doc.tables:
                table_rows = []
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    table_rows.append(" | ".join(row_text))
                tables_text.append("\n".join(table_rows))
            
            # Combine all text
            all_text = paragraphs + tables_text
            return "\n\n".join(all_text)
            
        except Exception as e:
            logger.error(f"Error extracting DOCX text: {e}")
            raise
    
    def _process_markdown(self, file_path: Path) -> str:
        """Extract text from Markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _chunk_text(
        self,
        text: str,
        source_file: str
    ) -> List[DocumentChunk]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Text to chunk
            source_file: Source file name
            
        Returns:
            List of DocumentChunk objects
        """
        # Clean text
        text = self._clean_text(text)
        
        if not text:
            logger.warning(f"No text content found in {source_file}")
            return []
        
        chunks = []
        chunk_index = 0
        
        # Split text into chunks
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for last period, newline, or space
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('\n', start, end),
                    text.rfind(' ', start, end)
                )
                
                if sentence_end > start:
                    end = sentence_end + 1
            
            # Extract chunk
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = DocumentChunk(
                    content=chunk_text,
                    source_file=source_file,
                    chunk_index=chunk_index,
                    metadata={
                        'original_length': len(text),
                        'char_start': start,
                        'char_end': end
                    }
                )
                chunks.append(chunk)
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.overlap
        
        logger.debug(
            f"Chunked {source_file}: {len(text)} chars → {len(chunks)} chunks"
        )
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (optional)
        # text = re.sub(r'[^\w\s\.\,\!\?\-]', '', text)
        
        # Remove URLs (optional)
        # text = re.sub(r'http\S+', '', text)
        
        # Remove email addresses (optional)
        # text = re.sub(r'\S+@\S+', '', text)
        
        return text.strip()
    
    def merge_chunks(
        self,
        chunks: List[DocumentChunk],
        merge_size: int
    ) -> List[DocumentChunk]:
        """
        Merge small chunks together for efficiency
        
        Args:
            chunks: List of chunks
            merge_size: Number of chunks to merge
            
        Returns:
            List of merged chunks
        """
        merged = []
        
        for i in range(0, len(chunks), merge_size):
            chunk_group = chunks[i:i + merge_size]
            
            # Merge content
            merged_content = " ".join([chunk.content for chunk in chunk_group])
            
            # Create new merged chunk
            merged_chunk = DocumentChunk(
                content=merged_content,
                source_file=chunk_group[0].source_file,
                chunk_index=i // merge_size,
                metadata={
                    'merged_from_chunks': [c.chunk_id for c in chunk_group],
                    'original_count': len(chunk_group)
                }
            )
            merged.append(merged_chunk)
        
        logger.info(f"Merged {len(chunks)} chunks into {len(merged)} chunks")
        return merged
    
    def filter_short_chunks(
        self,
        chunks: List[DocumentChunk],
        min_length: int = 50
    ) -> List[DocumentChunk]:
        """
        Filter out chunks below minimum length
        
        Args:
            chunks: List of chunks
            min_length: Minimum character length
            
        Returns:
            Filtered list of chunks
        """
        filtered = [c for c in chunks if len(c.content) >= min_length]
        
        removed = len(chunks) - len(filtered)
        if removed > 0:
            logger.info(f"Filtered out {removed} short chunks")
        
        return filtered
    
    def deduplicate_chunks(
        self,
        chunks: List[DocumentChunk],
        similarity_threshold: float = 0.95
    ) -> List[DocumentChunk]:
        """
        Remove duplicate or near-duplicate chunks
        
        Args:
            chunks: List of chunks
            similarity_threshold: Threshold for duplicate detection (0-1)
            
        Returns:
            Deduplicated list
        """
        if not chunks:
            return chunks
        
        unique = []
        
        for chunk in chunks:
            is_duplicate = False
            
            for existing in unique:
                # Simple string similarity check
                similarity = self._calculate_similarity(
                    chunk.content,
                    existing.content
                )
                
                if similarity >= similarity_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique.append(chunk)
        
        removed = len(chunks) - len(unique)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate chunks")
        
        return unique
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate simple string similarity
        Uses character overlap ratio
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score 0-1
        """
        shorter = min(len(text1), len(text2))
        longer = max(len(text1), len(text2))
        
        if longer == 0:
            return 1.0
        
        # Count matching characters
        matches = sum(1 for a, b in zip(text1, text2) if a == b)
        
        return matches / longer
    
    def get_statistics(self, chunks: List[DocumentChunk]) -> Dict:
        """
        Get statistics about document chunks
        
        Args:
            chunks: List of chunks
            
        Returns:
            Dictionary with statistics
        """
        if not chunks:
            return {
                'total_chunks': 0,
                'total_characters': 0,
                'avg_chunk_size': 0,
                'unique_sources': 0
            }
        
        total_chars = sum(len(chunk.content) for chunk in chunks)
        sources = set(chunk.source_file for chunk in chunks)
        
        return {
            'total_chunks': len(chunks),
            'total_characters': total_chars,
            'avg_chunk_size': total_chars / len(chunks),
            'min_chunk_size': min(len(chunk.content) for chunk in chunks),
            'max_chunk_size': max(len(chunk.content) for chunk in chunks),
            'unique_sources': len(sources),
            'sources': list(sources)
        }
    
    def export_chunks(
        self,
        chunks: List[DocumentChunk],
        output_path: str,
        format: str = 'json'
    ) -> None:
        """
        Export chunks to file for inspection
        
        Args:
            chunks: List of chunks
            output_path: Output file path
            format: Export format (json, csv, txt)
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if format == 'json':
                import json
                with open(output_path, 'w') as f:
                    data = [chunk.to_dict() for chunk in chunks]
                    json.dump(data, f, indent=2, default=str)
            
            elif format == 'csv':
                import csv
                with open(output_path, 'w', newline='') as f:
                    if chunks:
                        writer = csv.DictWriter(
                            f,
                            fieldnames=chunks[0].to_dict().keys()
                        )
                        writer.writeheader()
                        for chunk in chunks:
                            writer.writerow(chunk.to_dict())
            
            elif format == 'txt':
                with open(output_path, 'w') as f:
                    for chunk in chunks:
                        f.write(f"--- Chunk {chunk.chunk_index} ---\n")
                        f.write(f"Source: {chunk.source_file}\n")
                        f.write(f"ID: {chunk.chunk_id}\n")
                        f.write(f"{chunk.content}\n\n")
            
            logger.info(f"Exported {len(chunks)} chunks to {output_path}")
            
        except Exception as e:
            logger.error(f"Error exporting chunks: {e}")
            raise