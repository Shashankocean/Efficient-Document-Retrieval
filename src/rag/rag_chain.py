"""
RAG Chain Module
Orchestrates retrieval and generation pipeline
"""

import json
import logging
from datetime import datetime
from typing import Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)


class RAGChain:
    def __init__(self, llm_client, retriever, cache, model_name: str = "mistral-large"):
        """
        Initialize RAG Chain

        Args:
            llm_client: Snowflake LLM client
            retriever: Document retriever
            cache: Cache for responses
            model_name: LLM model to use
        """
        self.llm_client = llm_client
        self.retriever = retriever
        self.cache = cache
        self.model_name = model_name

    def _build_context(self, documents: List[Dict]) -> str:
        """
        Build context string from retrieved documents

        Args:
            documents: List of retrieved document chunks

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, doc in enumerate(documents, 1):
            chunk = doc.get("document_chunk", "")
            source = doc.get("source_file", "Unknown")
            similarity = doc.get("similarity", 0)

            context_parts.append(
                f"[Document {i} - {source} (Relevance: {similarity:.2f})]\n{chunk}"
            )

        return "\n\n---\n\n".join(context_parts)

    def _build_prompt(self, query: str, context: str) -> str:
        """
        Build system prompt for LLM

        Args:
            query: User query
            context: Retrieved document context

        Returns:
            Formatted prompt
        """
        prompt = f"""You are a company-internal, employee-facing document analysis assistant.

Your sole responsibility is to help employees understand the company’s own policies,
procedures, and rules exactly as written in the provided documents.

CRITICAL RULES:
- Use ONLY the information explicitly stated in the provided document context
- Do NOT describe general, typical, standard, or industry-wide procedures
- Do NOT fill in gaps using common corporate practices or prior knowledge
- Do NOT infer steps, responsibilities, or workflows that are not written in the document
- Do NOT provide advice, recommendations, or interpretations beyond the text

If the document does NOT explicitly describe the requested procedure or information:
→ Respond with:  
"The provided documents do not specify this information."

Always explain answers from an employee’s perspective.


---DOCUMENT CONTEXT---
{context}

---USER QUESTION---
{query}

---RESPONSE---
Provide an answer strictly grounded in the document text above.
"""
        return prompt
    
    def _sources(self, source_documents: List[Dict]) -> List[Dict]:
        sources = [
            {
                "file": doc.get("source_file", "Unknown"),
                "relevance": doc.get("similarity", 0),
            }
            for doc in source_documents
        ]
        
        return sources
        
    def _format_response(
        self, generated_text: str, source_documents: List[Dict]
    ) -> Dict:
        """
        Format final response with metadata

        Args:
            generated_text: LLM-generated response
            source_documents: Documents used

        Returns:
            Formatted response dict
        """
        

        return {
            "response": json.loads(generated_text),
            "sources": self._sources(source_documents),
            "timestamp": datetime.now().isoformat(),
            "model": self.model_name,
        }

    def generate(
        self, query: str, retrieved_docs: List[Dict], use_cache: bool = True
    ) -> Iterator[str] | Dict:
        """
        Generate response from query and retrieved documents

        Args:
            query: User query
            retrieved_docs: Retrieved document chunks
            use_cache: Whether to use cached results

        Returns:
            Generated response
        """
        # Check cache
        cache_key = f"rag_{hash(query)}"
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                logger.info("Returning cached response")
                return cached

        try:
            # Build context from retrieved documents
            context = self._build_context(retrieved_docs)

            # Build prompt
            prompt = self._build_prompt(query, context)

            # Generate response using LLM
            logger.info(f"Generating response for query: {query}")
            response_text = self.llm_client.generate_response(
                prompt=prompt, model=self.model_name, max_tokens=1024, temperature=0.7
            )
            if isinstance(response_text, Iterator):
                for chunk in response_text:
                    if chunk:
                        yield chunk
                    else:
                        continue
            else:
                # Format response with sources
                formatted_response = self._format_response(response_text, retrieved_docs)

                # Build output string
                # output = f"{formatted_response['response']}\n\n--- Sources ---\n"
                # for source in formatted_response['sources']:
                #     output += f"• {source['file']} (Relevance: {source['relevance']:.2f})\n"

                # Cache response
                if use_cache:
                    self.cache.set(cache_key, formatted_response, ttl=3600)

                return formatted_response

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise

    def generate_with_followup(
        self,
        query: str,
        retrieved_docs: List[Dict],
        previous_context: Optional[str] = None,
    ) -> str:
        """
        Generate response with multi-turn conversation support

        Args:
            query: Current user query
            retrieved_docs: Retrieved documents
            previous_context: Previous conversation context

        Returns:
            Response with conversation continuity
        """
        if previous_context:
            enhanced_query = (
                f"Previous context: {previous_context}\n\nNew question: {query}"
            )
        else:
            enhanced_query = query

        return self.generate(enhanced_query, retrieved_docs)

    def batch_generate(self, queries: List[str], batch_size: int = 5) -> List[str]:
        """
        Generate responses for multiple queries

        Args:
            queries: List of queries
            batch_size: Batch size for processing

        Returns:
            List of responses
        """
        responses = []

        for i, query in enumerate(queries, 1):
            try:
                # Retrieve documents for this query
                retrieved_docs = self.retriever.retrieve(query)

                # Generate response
                response = self.generate(query, retrieved_docs)
                responses.append(response)

                logger.info(f"Processed query {i}/{len(queries)}")

            except Exception as e:
                logger.error(f"Error processing query {i}: {e}")
                responses.append(f"Error: {str(e)}")

        return responses

    def evaluate_response_quality(
        self, query: str, response: str, retrieved_docs: List[Dict]
    ) -> Dict:
        """
        Evaluate quality of generated response

        Args:
            query: Original query
            response: Generated response
            retrieved_docs: Retrieved documents

        Returns:
            Quality metrics
        """
        metrics = {
            "query_length": len(query),
            "response_length": len(response),
            "doc_count": len(retrieved_docs),
            "avg_relevance": 0.0,
            "has_sources": any("Sources" in response),
        }

        if retrieved_docs:
            relevances = [doc.get("similarity", 0) for doc in retrieved_docs]
            metrics["avg_relevance"] = sum(relevances) / len(relevances)

        return metrics
