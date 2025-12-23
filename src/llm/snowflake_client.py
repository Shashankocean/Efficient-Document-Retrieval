"""
Snowflake LLM Client Module
Handles connections and API calls to Snowflake's SQL AI functions
"""
from collections.abc import Iterator
import json
import logging
from re import I
from typing import List, Dict, Optional
import snowflake.connector
from snowflake.cortex import complete
from snowflake.connector.errors import DatabaseError
from snowflake.snowpark import Session


logger = logging.getLogger(__name__)


class SnowflakeClient:
    def __init__(
        self,
        account: str,
        user: str,
        password: str,
        database: str,
        schema: str,
        warehouse: str
    ):
        """
        Initialize Snowflake connection
        
        Args:
            account: Snowflake account identifier
            user: Snowflake username
            password: Snowflake password
            database: Database name
            schema: Schema name
            warehouse: Compute warehouse
        """
        self.account = account
        self.user = user
        self.database = database
        self.schema = schema
        self.warehouse = warehouse

        try:
            self.conn = snowflake.connector.connect(
                account=account,
                user=user,
                password=password,
                database=database,
                schema=schema,
                warehouse=warehouse
            )
            self.cursor = self.conn.cursor()
            self.session = Session.builder.configs({"connection": self.conn}).create()

            logger.info("Successfully connected to Snowflake")
        except DatabaseError as e:
            logger.error(f"Failed to connect to Snowflake: {e}")
            raise
    
    def execute_query(self, query: str, params: Optional[List] = None) -> List[Dict]:
        """
        Execute SQL query and return results
        
        Args:
            query: SQL query string
            params: Query parameters
            
        Returns:
            List of result dictionaries
        """
        try:
            if params:
                self.cursor.execute(query, params)
            else:
                self.cursor.execute(query)
            
            columns = [desc[0] for desc in self.cursor.description or []]
            results = [dict(zip(columns, row)) for row in self.cursor.fetchall()]
            
            return results
        except DatabaseError as e:
            logger.error(f"Query execution error: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str], model: str = "snowflake-arctic-embed-m") -> List[List[float]]:
        """
        Generate embeddings using Snowflake's embedding function
        
        Args:
            texts: List of texts to embed
            model: Embedding model name
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        for text in texts:
            # Escape quotes in text
            escaped_text = text.replace("'", "''")
            
            # Use Snowflake's embedding SQL function
            query = f"""
            SELECT snowflake.cortex.embed_text_768('{model}', '{escaped_text}') as EMBEDDING
            """
            
            try:
                result = self.execute_query(query)
                if result and 'EMBEDDING' in result[0]:
                    embeddings.append(result[0]['EMBEDDING'])
            except Exception as e:
                logger.error(f"Error generating embedding: {e}")
                # Return zero vector on error
                embeddings.append([0.0] * 768)
        
        return embeddings
    
    def generate_response(
        self,
        prompt: str,
        model: str = "mistral-large",
        max_tokens: int = 1024,
        temperature: float = 0.5,
        stream: bool = True,
    ) -> Iterator[any] | str:
        """
        Generate text using Snowflake's LLM (Cortex).

        Uses the snowflake.cortex python package for streaming when available.

        Args:
            prompt: Input prompt
            model: LLM model name
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            stream: If True, return a generator yielding incremental text chunks

        Returns:
            Generated text string when stream=False or a generator yielding strings when stream=True
        """
        try:
            if stream:
                    escaped_prompt = prompt.replace("'", "''")
                    response_generator = complete(
                    model=model,
                    prompt=escaped_prompt,
                    session=self.session,
                    stream=True,
                    options={
                        'max_tokens': max_tokens,
                        'temperature': temperature
                    }
                )

                    # Iterate over the generator to print the response chunks as they arrive
                    for chunk in response_generator:
                        if chunk:
                            yield chunk
            else:
            # Use SQL-based Cortex if Streaming not requested
            # Escape single quotes for SQL path
                escaped_prompt = prompt.replace("'", "''")
                query = f"""
                SELECT snowflake.cortex.complete(
                    '{model}',
                    [{{
                        'role': 'user',
                        'content': '{escaped_prompt}'}}],
                    {{
                        'max_tokens': {max_tokens},
                        'temperature': {temperature}
                    }}
                ) as RESPONSE
                """

                result = self.execute_query(query)
                if result and "RESPONSE" in result[0]:
                    full = result[0]["RESPONSE"]
                    return full if full else ""
                    
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def create_vector_table(self, table_name: str) -> None:
        """
        Create vector table for storing document embeddings
        
        Args:
            table_name: Name of the vector table
        """
        query = f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            id STRING PRIMARY KEY,
            document_chunk STRING,
            source_file STRING,
            chunk_index INTEGER,
            embedding VECTOR(FLOAT, 768),
            metadata OBJECT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        try:
            self.cursor.execute(query)
            self.conn.commit()
            logger.info(f"Vector table '{table_name}' created/verified")
        except DatabaseError as e:
            if "already exists" in str(e):
                logger.info(f"Table '{table_name}' already exists")
            else:
                logger.error(f"Error creating vector table: {e}")
                raise
    
    def insert_vectors(
        self,
        table_name: str,
        records: List[Dict]
    ) -> None:
        """
        Insert vector records into table
        
        Args:
            table_name: Target table name
            records: List of records with id, text, embedding, metadata
        """
        for record in records:
            query = f"""
            INSERT INTO {table_name} (id, document_chunk, source_file, chunk_index, embedding, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            """
            
            try:
                self.cursor.execute(
                    query,
                    (
                        record['id'],
                        record['chunk'],
                        record['source'],
                        record['chunk_index'],
                        record['embedding'],
                        str(record.get('metadata', {}))
                    )
                )
            except DatabaseError as e:
                logger.error(f"Error inserting vector record: {e}")
                continue
        
        self.conn.commit()
        logger.info(f"Inserted {len(records)} vectors into {table_name}")
    
    def similarity_search(
        self,
        table_name: str,
        query_embedding: List[float],
        k: int = 5
    ) -> List[Dict]:
        """
        Perform vector similarity search
        
        Args:
            table_name: Source table
            query_embedding: Query embedding vector
            k: Number of results
            
        Returns:
            List of similar documents
        """
        # Convert embedding to SQL format
        embedding_str = str(query_embedding).replace('[', '[').replace(']', ']')
        
        query = f"""
        SELECT 
            id,
            document_chunk,
            source_file,
            VECTOR_COSINE_SIMILARITY(embedding, '{embedding_str}') as similarity
        FROM {table_name}
        ORDER BY similarity DESC
        LIMIT {k}
        """
        
        try:
            results = self.execute_query(query)
            return results
        except Exception as e:
            logger.error(f"Similarity search error: {e}")
            return []
    
    def close(self) -> None:
        """Close Snowflake connection"""
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()
        logger.info("Snowflake connection closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()