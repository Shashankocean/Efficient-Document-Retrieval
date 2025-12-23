"""
Vector Store Module
Manages vector storage and retrieval in Snowflake
"""

import logging
import json
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)



class VectorStore:
    """
    Vector store for managing document embeddings in Snowflake
    """
    
    def __init__(
        self,
        snowflake_client,
        table_name: str = "document_embeddings",
        embedding_dim: int = 768
    ):
        """
        Initialize vector store
        
        Args:
            snowflake_client: Snowflake client instance
            table_name: Name of the vector table
            embedding_dim: Dimension of embeddings
        """
        self.snowflake_client = snowflake_client
        self.table_name = table_name
        self.embedding_dim = embedding_dim
        self.fully_qualified_table = f"{snowflake_client.database}.{snowflake_client.schema}.{table_name}"
        
        self._initialize_table()
        logger.info(f"VectorStore initialized with table: {self.fully_qualified_table}")
    
    def _initialize_table(self) -> None:
        """Create vector table if it doesn't exist"""
        try:
            create_table_query = f"""
            CREATE TABLE IF NOT EXISTS {self.fully_qualified_table} (
                id STRING PRIMARY KEY,
                chunk_id STRING NOT NULL,
                document_chunk STRING NOT NULL,
                source_file STRING NOT NULL,
                chunk_index INTEGER NOT NULL,
                embedding VECTOR(FLOAT, {self.embedding_dim}),
                metadata VARIANT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP(),
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
            )
            """
            
            self.snowflake_client.cursor.execute(create_table_query)
            self.snowflake_client.conn.commit()
            logger.info(f"Vector table {self.fully_qualified_table} initialized")
            
        except Exception as e:
            if "already exists" not in str(e):
                logger.error(f"Error initializing vector table: {e}")
                raise
    
    def add_documents(
        self,
        chunks: List,
        batch_size: int = 50
    ) -> Dict:
        """
        Add document chunks to vector store
        
        Args:
            chunks: List of DocumentChunk objects
            batch_size: Number of chunks to process at once
            
        Returns:
            Dictionary with insertion statistics
        """
        if not chunks:
            logger.warning("No chunks provided for insertion")
            return {
                'total_inserted': 0,
                'total_failed': 0,
                'failed_chunks': []
            }
        
        total_inserted = 0
        total_failed = 0
        failed_chunks = []
        
        try:
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                
                batch_results = self._insert_batch(batch)
                total_inserted += batch_results['inserted']
                total_failed += batch_results['failed']
                failed_chunks.extend(batch_results['failed_ids'])
                
                logger.debug(
                    f"Batch {i//batch_size + 1}: "
                    f"inserted {batch_results['inserted']}, "
                    f"failed {batch_results['failed']}"
                )
            
            logger.info(
                f"Document insertion complete: "
                f"{total_inserted} inserted, {total_failed} failed"
            )
            
            return {
                'total_inserted': total_inserted,
                'total_failed': total_failed,
                'failed_chunks': failed_chunks,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            raise
    
    def _insert_batch(self, chunks: List) -> Dict:
        """Insert a batch of chunks with embeddings"""
        inserted = 0
        failed = 0
        failed_ids = []
        
        try:
            for chunk in chunks:
                try:
                    self._insert_single_chunk(chunk)
                    inserted += 1
                except Exception as e:
                    logger.warning(f"Failed to insert chunk {chunk.chunk_id}: {e}")
                    failed += 1
                    failed_ids.append(chunk.chunk_id)
            
            self.snowflake_client.conn.commit()
            
        except Exception as e:
            logger.error(f"Error in batch insertion: {e}")
            self.snowflake_client.conn.rollback()
            failed += len(chunks) - inserted
        
        return {
            'inserted': inserted,
            'failed': failed,
            'failed_ids': failed_ids
        }
    
    def _insert_single_chunk(self, chunk) -> None:
        """Insert a single chunk with embedding"""
        try:
            embeddings = self.snowflake_client.generate_embeddings(
                [chunk.content]
            )
            embedding = embeddings[0] if embeddings else [0.0] * self.embedding_dim
            
            record_id = str(uuid.uuid4())
            
            metadata = {
                'chunk_id': chunk.chunk_id,
                **chunk.metadata
            }
            metadata_json = json.dumps(metadata)
            
            escaped_chunk = chunk.content.replace("'", "''")
            
            insert_query = f"""
            INSERT INTO {self.fully_qualified_table} 
            (id, chunk_id, document_chunk, source_file, chunk_index, embedding, metadata)
            SELECT
                '{record_id}',
                '{chunk.chunk_id}',
                '{escaped_chunk}',
                '{chunk.source_file.replace('\\', '\\\\')}',
                {chunk.chunk_index},
                {embedding}::VECTOR(FLOAT, {self.embedding_dim}),
                PARSE_JSON('{metadata_json}')
            
            """
            
            self.snowflake_client.cursor.execute(insert_query)
            
        except Exception as e:
            logger.error(f"Error inserting chunk {chunk.chunk_id}: {e}")
            raise
    
    def search(
        self,
        query_embedding: List[float],
        k: int = 5,
        similarity_threshold: float = 0.3,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            similarity_threshold: Minimum similarity score
            filters: Optional filters (source_file, etc.)
            
        Returns:
            List of similar documents with scores
        """
        try:
            embedding_str = str(query_embedding).replace('[', '[').replace(']', ']')
            
            base_query = f"""
            SELECT 
                id,
                chunk_id,
                document_chunk,
                source_file,
                chunk_index,
                metadata,
                VECTOR_COSINE_SIMILARITY(embedding, {embedding_str}::VECTOR(FLOAT, {self.embedding_dim})) as similarity_score,
                created_at
            FROM {self.fully_qualified_table}
            WHERE VECTOR_COSINE_SIMILARITY(embedding, {embedding_str}::VECTOR(FLOAT, {self.embedding_dim})) >= {similarity_threshold}
            """
            
            if filters:
                base_query += self._build_filter_clause(filters)
            
            base_query += f"""
            ORDER BY similarity_score DESC
            LIMIT {k}
            """
            
            results = self.snowflake_client.execute_query(base_query)
            
            processed_results = [
                {
                    'id': r.get('ID'),
                    'chunk_id': r.get('CHUNK_ID'),
                    'document_chunk': r.get('DOCUMENT_CHUNK'),
                    'source_file': r.get('SOURCE_FILE'),
                    'chunk_index': r.get('CHUNK_INDEX'),
                    'similarity': float(r.get('SIMILARITY_SCORE', 0)),
                    'metadata': json.loads(r.get('METADATA', '{}')) if isinstance(r.get('METADATA'), str) else r.get('METADATA', {}),
                    'created_at': r.get('CREATED_AT')
                }
                for r in results
            ]
            
            logger.debug(f"Search returned {len(processed_results)} results")
            return processed_results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            raise
    
    def _build_filter_clause(self, filters: Dict) -> str:
        """Build WHERE clause filters"""
        conditions = []
        
        if 'source_file' in filters:
            source = filters['source_file'].replace("'", "''")
            conditions.append(f"source_file = '{source}'")
        
        if 'chunk_index' in filters:
            conditions.append(f"chunk_index = {filters['chunk_index']}")
        
        if 'metadata_key' in filters and 'metadata_value' in filters:
            key = filters['metadata_key']
            value = filters['metadata_value']
            conditions.append(f"metadata['{key}'] = '{value}'")
        
        if conditions:
            return " AND " + " AND ".join(conditions)
        
        return ""
    
    def update_chunk(
        self,
        chunk_id: str,
        updated_content: str,
        metadata_update: Optional[Dict] = None
    ) -> bool:
        """
        Update a chunk in the vector store
        
        Args:
            chunk_id: ID of chunk to update
            updated_content: New content
            metadata_update: Updated metadata
            
        Returns:
            True if successful
        """
        try:
            embeddings = self.snowflake_client.generate_embeddings([updated_content])
            embedding = embeddings[0] if embeddings else [0.0] * self.embedding_dim
            
            escaped_content = updated_content.replace("'", "''")
            
            metadata_clause = ""
            if metadata_update:
                metadata_json = json.dumps(metadata_update)
                metadata_clause = f", metadata = PARSE_JSON('{metadata_json}')"
            
            update_query = f"""
            UPDATE {self.fully_qualified_table}
            SET 
                document_chunk = '{escaped_content}',
                embedding = '{embedding}'::VECTOR(FLOAT, {self.embedding_dim}),
                updated_at = CURRENT_TIMESTAMP()
                {metadata_clause}
            WHERE chunk_id = '{chunk_id}'
            """
            
            self.snowflake_client.cursor.execute(update_query)
            self.snowflake_client.conn.commit()
            
            logger.info(f"Updated chunk {chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating chunk {chunk_id}: {e}")
            self.snowflake_client.conn.rollback()
            return False
    
    def delete_chunk(self, chunk_id: str) -> bool:
        """
        Delete a chunk from vector store
        
        Args:
            chunk_id: ID of chunk to delete
            
        Returns:
            True if successful
        """
        try:
            delete_query = f"""
            DELETE FROM {self.fully_qualified_table}
            WHERE chunk_id = '{chunk_id}'
            """
            
            self.snowflake_client.cursor.execute(delete_query)
            self.snowflake_client.conn.commit()
            
            logger.info(f"Deleted chunk {chunk_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting chunk {chunk_id}: {e}")
            self.snowflake_client.conn.rollback()
            return False
    
    def delete_by_source(self, source_file: str) -> int:
        """
        Delete all chunks from a source file
        
        Args:
            source_file: Source file path
            
        Returns:
            Number of deleted chunks
        """
        try:
            delete_query = f"""
            DELETE FROM {self.fully_qualified_table}
            WHERE source_file = '{source_file}'
            """
            
            self.snowflake_client.cursor.execute(delete_query)
            self.snowflake_client.conn.commit()
            
            deleted_count = self.snowflake_client.cursor.rowcount
            logger.info(f"Deleted {deleted_count} chunks from {source_file}")
            
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error deleting chunks by source: {e}")
            self.snowflake_client.conn.rollback()
            return 0
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Get a specific chunk by ID"""
        try:
            query = f"""
            SELECT 
                id,
                chunk_id,
                document_chunk,
                source_file,
                chunk_index,
                metadata,
                created_at,
                updated_at
            FROM {self.fully_qualified_table}
            WHERE chunk_id = '{chunk_id}'
            """
            
            results = self.snowflake_client.execute_query(query)
            
            if results:
                r = results[0]
                return {
                    'id': r.get('ID'),
                    'chunk_id': r.get('CHUNK_ID'),
                    'content': r.get('DOCUMENT_CHUNK'),
                    'source_file': r.get('SOURCE_FILE'),
                    'chunk_index': r.get('CHUNK_INDEX'),
                    'metadata': json.loads(r.get('METADATA', '{}')) if isinstance(r.get('METADATA'), str) else r.get('METADATA', {}),
                    'created_at': r.get('CREATED_AT'),
                    'updated_at': r.get('UPDATED_AT')
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving chunk {chunk_id}: {e}")
            return None
    
    def get_chunks_by_source(self, source_file: str) -> List[Dict]:
        """Get all chunks from a source file"""
        try:
            query = f"""
            SELECT 
                id,
                chunk_id,
                document_chunk,
                source_file,
                chunk_index,
                metadata,
                created_at
            FROM {self.fully_qualified_table}
            WHERE source_file = '{source_file}'
            ORDER BY chunk_index ASC
            """
            
            results = self.snowflake_client.execute_query(query)
            
            processed = [
                {
                    'id': r.get('ID'),
                    'chunk_id': r.get('CHUNK_ID'),
                    'content': r.get('DOCUMENT_CHUNK'),
                    'source_file': r.get('SOURCE_FILE'),
                    'chunk_index': r.get('CHUNK_INDEX'),
                    'metadata': json.loads(r.get('METADATA', '{}')) if isinstance(r.get('METADATA'), str) else r.get('METADATA', {}),
                    'created_at': r.get('CREATED_AT')
                }
                for r in results
            ]
            
            return processed
            
        except Exception as e:
            logger.error(f"Error retrieving chunks from {source_file}: {e}")
            return []
    
    def get_statistics(self) -> Dict:
        """Get vector store statistics"""
        try:
            stats_query = f"""
            SELECT 
                COUNT(*) as total_chunks,
                COUNT(DISTINCT source_file) as unique_sources,
                MIN(created_at) as earliest_chunk,
                MAX(created_at) as latest_chunk,
                AVG(LENGTH(document_chunk)) as avg_chunk_length
            FROM {self.fully_qualified_table}
            """
            
            results = self.snowflake_client.execute_query(stats_query)
            
            if results:
                r = results[0]
                return {
                    'total_chunks': int(r.get('TOTAL_CHUNKS', 0)),
                    'unique_sources': int(r.get('UNIQUE_SOURCES', 0)),
                    'earliest_chunk': r.get('EARLIEST_CHUNK'),
                    'latest_chunk': r.get('LATEST_CHUNK'),
                    'avg_chunk_length': float(r.get('AVG_CHUNK_LENGTH', 0))
                }
            
            return {
                'total_chunks': 0,
                'unique_sources': 0,
                'earliest_chunk': None,
                'latest_chunk': None,
                'avg_chunk_length': 0
            }
            
        except Exception as e:
            logger.error(f"Error getting vector store statistics: {e}")
            return {}
    
    def list_sources(self) -> List[str]:
        """Get list of all source files"""
        try:
            query = f"""
            SELECT DISTINCT source_file
            FROM {self.fully_qualified_table}
            ORDER BY source_file
            """
            
            results = self.snowflake_client.execute_query(query)
            sources = [r.get('SOURCE_FILE') for r in results if r.get('SOURCE_FILE')]
            
            return sources
            
        except Exception as e:
            logger.error(f"Error listing sources: {e}")
            return []
    
    def clear_table(self) -> bool:
        """Clear all data from vector store"""
        try:
            delete_query = f"DELETE FROM {self.fully_qualified_table}"
            
            self.snowflake_client.cursor.execute(delete_query)
            self.snowflake_client.conn.commit()
            
            logger.warning("Vector store table cleared")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            self.snowflake_client.conn.rollback()
            return False
    
    def create_index(self) -> bool:
        """Create vector index for faster searches"""
        try:
            index_query = f"""
            CREATE VECTOR INDEX IF NOT EXISTS {self.table_name}_vec_idx
            ON {self.fully_qualified_table}(embedding)
            """
            
            self.snowflake_client.cursor.execute(index_query)
            self.snowflake_client.conn.commit()
            
            logger.info("Vector index created")
            return True
            
        except Exception as e:
            if "already exists" not in str(e):
                logger.error(f"Error creating vector index: {e}")
            return False
    
    def bulk_update_metadata(
        self,
        chunk_ids: List[str],
        metadata_update: Dict
    ) -> int:
        """Update metadata for multiple chunks"""
        updated = 0
        
        try:
            metadata_json = json.dumps(metadata_update)
            
            for chunk_id in chunk_ids:
                try:
                    update_query = f"""
                    UPDATE {self.fully_qualified_table}
                    SET metadata = PARSE_JSON('{metadata_json}'),
                        updated_at = CURRENT_TIMESTAMP()
                    WHERE chunk_id = '{chunk_id}'
                    """
                    
                    self.snowflake_client.cursor.execute(update_query)
                    updated += 1
                except Exception as e:
                    logger.warning(f"Failed to update metadata for {chunk_id}: {e}")
            
            self.snowflake_client.conn.commit()
            logger.info(f"Updated metadata for {updated} chunks")
            
            return updated
            
        except Exception as e:
            logger.error(f"Error in bulk metadata update: {e}")
            self.snowflake_client.conn.rollback()
            return updated