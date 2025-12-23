"""
Snowflake-based RAG System for Document Chat
Main application entry point
"""

import dis
import logging
from operator import ne
import os
from pathlib import Path
from typing import Dict, Iterator, List

import json
from regex import D
import streamlit as st
from numpy import place
from pyaml_env import parse_config

from src.llm.snowflake_client import SnowflakeClient
from src.rag.document_processor import DocumentProcessor
from src.rag.rag_chain import RAGChain
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore
from src.utils.cache import Cache
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_config(config_path: str = "config/model_config.yaml") -> dict:
    """Load configuration from YAML file"""
    return parse_config(Path(config_path))


class RAGApplication:
    def __init__(self, config: dict):
        self.config = config
        self.cache = Cache()

        # Initialize Snowflake client
        self.llm_client = SnowflakeClient(
            account=config["snowflake"]["account"],
            user=config["snowflake"]["user"],
            password=config["snowflake"]["password"],
            database=config["snowflake"]["database"],
            schema=config["snowflake"]["schema"],
            warehouse=config["snowflake"]["warehouse"],
        )

        # Initialize document processing
        self.doc_processor = DocumentProcessor(
            chunk_size=config["rag"]["chunk_size"],
            overlap=config["rag"]["chunk_overlap"],
        )

        # Initialize vector store
        self.vector_store = VectorStore(
            snowflake_client=self.llm_client,
            table_name=config["snowflake"]["vector_table"],
        )

        # Initialize retriever
        self.retriever = Retriever(
            vector_store=self.vector_store,
            k=config["rag"]["top_k"],
            similarity_threshold=config["rag"]["similarity_threshold"],
        )

        # Initialize RAG chain
        self.rag_chain = RAGChain(
            llm_client=self.llm_client,
            retriever=self.retriever,
            cache=self.cache,
            model_name=config["snowflake"]["model_name"],
        )

        logger.info("RAG Application initialized successfully")

    def load_documents(self, document_paths: List[str]) -> None:
        """Load and process documents"""
        logger.info(f"Loading documents from {len(document_paths)} paths")

        for path in document_paths:
            documents = self.doc_processor.process_file(path)
            logger.info(f"Processed {len(documents)} chunks from {path}")

            # Store embeddings in vector store
            self.vector_store.add_documents(documents)

        logger.info("All documents loaded and indexed")

    def chat(self, query: str) -> Iterator[Dict] | Dict:
        """
        Process user query and generate response

        Args:
            query: User question about documents

        Returns:
            Generated response with sources
        """
        logger.info(f"Processing query: {query}")

        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(query)

        if not retrieved_docs:
            return "I couldn't find relevant information in the documents."

        # Generate response using RAG chain
        response = self.rag_chain.generate(query, retrieved_docs)
        
        if isinstance(response, Iterator):
            try:
                while True:
                    chunk = next(response)
                    yield {'response': chunk}
            except StopIteration:
                sources =self.rag_chain._sources(retrieved_docs)
                yield {'sources': sources}
        else:
            return response

    def interactive_chat(self) -> None:
        """Start interactive chat session"""
        print("\n=== Snowflake RAG Chat System ===")
        print("Type 'quit' to exit\n")

        while True:
            try:
                query = input("You: ").strip()

                if query.lower() == "quit":
                    print("Goodbye!")
                    break

                if not query:
                    continue

                response = self.chat(query)
                print(f"\nAssistant: {response}\n")

            except Exception as e:
                logger.error(f"Error in chat: {e}")
                print(f"Error: {e}")

  
            
    def streamlit_chat(self):
        """Start Streamlit chat session with simulated progressive streaming"""
        import time

        st.title("Snowflake RAG Chat System")

        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat messages from history on app rerun
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Accept user input
        if prompt := st.chat_input("Type your question here..."):
            # Display user message in chat message container
            st.chat_message("user").markdown(prompt)

            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})

            # Generate full response synchronously from RAG chain
            assistance_response = self.chat(prompt)
            
            assistance_response_text = ''
            
            # Simulated progressive streaming into Streamlit assistant message
            with st.chat_message("assistant"):
                placeholder = st.empty()
                chunk_size = 80
                message = ''
                source_files = []
                if isinstance(assistance_response, Iterator):
                    for chunk in assistance_response:
                        if 'response' in chunk:
                            message += chunk.get('response', '')
                            placeholder.markdown(message)
                        if 'sources' in chunk:
                            source_files = chunk.get('sources', [])
                    if source_files:
                            placeholder.markdown(message + '\n\n**---Sources ---**' + ' \n\n' + '\n -'.join({source['file'] for source in source_files}))
                else:
                    full_text = assistance_response['response']['choices'][0]['messages']
                    for i in range(0, len(full_text), chunk_size):
                        message += full_text[i : i + chunk_size]
                        placeholder.markdown(message)
                        time.sleep(0.1)  # Simulate delay for streaming effect
                    source_files = assistance_response.get('sources', [])
                    if source_files:
                        placeholder.markdown(message + '\n\n**---Sources ---** \n\n' + '\n -'.join({source['file'] for source in source_files}))
            
            # For chat history
            assistance_response_text = message + '\n\n**--- Sources ---** \n\n' + '\n -'.join({source['file'] for source in source_files})  
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": assistance_response_text})


def main():
    """Main entry point"""
    try:
        # Load configuration
        config = load_config()

        # Initialize application
        app = RAGApplication(config)

        # Load example documents
        doc_paths = [
            # "data/documents/sample1.pdf",
            # "data/documents/sample2.pdf",
            "data/documents/SOP_New_Software_Installation_Employee_Laptop.docx",
        ]

        # app.load_documents(doc_paths)

        # Start interactive chat
        # app.interactive_chat()
        app.streamlit_chat()

    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
