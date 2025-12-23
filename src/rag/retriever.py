"""
Retriever Module
Handles document retrieval using vector similarity search
"""

import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import time

logger = logging.getLogger(__name__)


class Retriever:
    """
    Document retriever using vector similarity search
    """
    
    def __init__(
        self,
        vector_store,
        k: int = 5,
        similarity_threshold: float = 0.3,
        enable_reranking: bool = False,
        cache_results: bool = True
    ):
        """
        Initialize retriever
        
        Args:
            vector_store: VectorStore instance
            k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
            enable_reranking: Whether to rerank results
            cache_results: Whether to cache retrieval results
        """
        self.vector_store = vector_store
        self.k = k
        self.similarity_threshold = similarity_threshold
        self.enable_reranking = enable_reranking
        self.cache_results = cache_results
        self.result_cache = {}
        
        logger.info(
            f"Retriever initialized: k={k}, "
            f"threshold={similarity_threshold}, "
            f"reranking={enable_reranking}"
        )
    
    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict] = None,
        use_cache: bool = True
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: Query text
            k: Number of documents (overrides default)
            filters: Optional filters
            use_cache: Whether to use cached results
            
        Returns:
            List of relevant documents with scores
        """
        k = k or self.k
        
        cache_key = self._generate_cache_key(query, filters)
        
        if use_cache and cache_key in self.result_cache:
            logger.debug("Returning cached retrieval results")
            return self.result_cache[cache_key]
        
        try:
            start_time = time.time()
            query_embedding = self.vector_store.snowflake_client.generate_embeddings(
                [query]
            )
            
            if not query_embedding or not query_embedding[0]:
                logger.warning("Failed to generate query embedding")
                return []
            
            query_embedding = query_embedding[0]
            
            results = self.vector_store.search(
                query_embedding=query_embedding,
                k=k * 2,
                similarity_threshold=self.similarity_threshold,
                filters=filters
            )
            
            if not results:
                logger.debug(f"No results found for query: {query}")
                return []
            
            if self.enable_reranking:
                results = self._rerank_results(query, results)
            
            results = results[:k]
            
            elapsed_time = time.time() - start_time
            logger.debug(
                f"Retrieved {len(results)} documents in {elapsed_time:.2f}s"
            )
            
            if self.cache_results:
                self.result_cache[cache_key] = results
            
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    def retrieve_with_context(
        self,
        query: str,
        context_size: int = 1,
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Retrieve documents with surrounding context chunks
        
        Args:
            query: Query text
            context_size: Number of surrounding chunks to include
            k: Number of main documents
            filters: Optional filters
            
        Returns:
            List of documents with context
        """
        k = k or self.k
        
        try:
            main_results = self.retrieve(query, k=k, filters=filters)
            
            enriched_results = []
            
            for result in main_results:
                chunks = self.vector_store.get_chunks_by_source(result['source_file'])
                current_index = result['chunk_index']
                
                context_chunks = self._get_context_chunks(
                    chunks,
                    current_index,
                    context_size
                )
                
                enriched_result = result.copy()
                enriched_result['context'] = context_chunks
                enriched_results.append(enriched_result)
            
            logger.debug(f"Retrieved {len(enriched_results)} results with context")
            return enriched_results
            
        except Exception as e:
            logger.error(f"Error retrieving with context: {e}")
            return self.retrieve(query, k=k, filters=filters)
    
    def _get_context_chunks(
        self,
        all_chunks: List[Dict],
        target_index: int,
        context_size: int
    ) -> List[Dict]:
        """Get surrounding context chunks"""
        context = []
        
        start_idx = max(0, target_index - context_size)
        end_idx = min(len(all_chunks), target_index + context_size + 1)
        
        for i in range(start_idx, end_idx):
            if i != target_index and i < len(all_chunks):
                context.append(all_chunks[i])
        
        return context
    
    def batch_retrieve(
        self,
        queries: List[str],
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[List[Dict]]:
        """
        Retrieve documents for multiple queries
        
        Args:
            queries: List of queries
            k: Number of documents per query
            filters: Optional filters
            
        Returns:
            List of result lists
        """
        k = k or self.k
        results = []
        
        for i, query in enumerate(queries, 1):
            try:
                query_results = self.retrieve(query, k=k, filters=filters)
                results.append(query_results)
                logger.debug(f"Processed query {i}/{len(queries)}")
            except Exception as e:
                logger.error(f"Error retrieving for query {i}: {e}")
                results.append([])
        
        return results
    
    def retrieve_by_source(
        self,
        source_file: str,
        k: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve all chunks from a specific source"""
        try:
            chunks = self.vector_store.get_chunks_by_source(source_file)
            return chunks[:k] if k else chunks
        except Exception as e:
            logger.error(f"Error retrieving by source: {e}")
            return []
    
    def retrieve_similar(
        self,
        chunk_id: str,
        k: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve documents similar to a specific chunk"""
        k = k or self.k
        
        try:
            chunk = self.vector_store.get_chunk_by_id(chunk_id)
            
            if not chunk:
                logger.warning(f"Chunk not found: {chunk_id}")
                return []
            
            query_embedding = self.vector_store.snowflake_client.generate_embeddings(
                [chunk['content']]
            )
            
            if not query_embedding:
                return []
            
            results = self.vector_store.search(
                query_embedding=query_embedding[0],
                k=k + 1,
                similarity_threshold=self.similarity_threshold
            )
            
            results = [r for r in results if r['chunk_id'] != chunk_id][:k]
            
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving similar documents: {e}")
            return []
    
    def _rerank_results(
        self,
        query: str,
        results: List[Dict]
    ) -> List[Dict]:
        """Rerank results using additional criteria"""
        try:
            query_tokens = set(query.lower().split())
            
            for result in results:
                content_tokens = set(result['document_chunk'].lower().split())
                overlap = len(query_tokens & content_tokens)
                
                boost = 1.0 + (overlap / len(query_tokens)) * 0.2
                result['similarity'] = result['similarity'] * boost
            
            results.sort(key=lambda x: x['similarity'], reverse=True)
            
            return results
            
        except Exception as e:
            logger.warning(f"Error in reranking: {e}")
            return results
    
    def _generate_cache_key(
        self,
        query: str,
        filters: Optional[Dict]
    ) -> str:
        """Generate cache key for query"""
        filter_str = str(sorted(filters.items())) if filters else "no_filters"
        return f"{hash(query)}_{hash(filter_str)}"
    
    def retrieve_with_threshold(
        self,
        query: str,
        similarity_threshold: Optional[float] = None,
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """Retrieve with custom similarity threshold"""
        threshold = similarity_threshold or self.similarity_threshold
        k = k or self.k
        
        try:
            query_embedding = self.vector_store.snowflake_client.generate_embeddings(
                [query]
            )
            
            if not query_embedding:
                return []
            
            results = self.vector_store.search(
                query_embedding=query_embedding[0],
                k=k,
                similarity_threshold=threshold,
                filters=filters
            )
            
            logger.debug(
                f"Retrieved {len(results)} results with threshold {threshold}"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error in threshold retrieval: {e}")
            return []
    
    def retrieve_with_date_filter(
        self,
        query: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        k: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve documents within a date range"""
        k = k or self.k
        
        try:
            all_results = self.retrieve(query, k=k*2)
            
            filtered_results = []
            for result in all_results:
                created_at = result.get('created_at')
                
                if start_date and created_at < start_date:
                    continue
                if end_date and created_at > end_date:
                    continue
                
                filtered_results.append(result)
            
            return filtered_results[:k]
            
        except Exception as e:
            logger.error(f"Error in date filtered retrieval: {e}")
            return self.retrieve(query, k=k)
    
    def retrieve_with_diversity(
        self,
        query: str,
        diversity_factor: float = 0.3,
        k: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve diverse results from different sources"""
        k = k or self.k
        
        try:
            raw_results = self.retrieve(query, k=k*3)
            
            diverse_results = []
            seen_sources = set()
            
            for result in raw_results:
                source = result['source_file']
                
                if source in seen_sources:
                    if diversity_factor < 1.0:
                        result['similarity'] *= diversity_factor
                    else:
                        continue
                
                diverse_results.append(result)
                seen_sources.add(source)
                
                if len(diverse_results) >= k:
                    break
            
            return diverse_results[:k]
            
        except Exception as e:
            logger.error(f"Error in diversity retrieval: {e}")
            return self.retrieve(query, k=k)
    
    def clear_cache(self) -> None:
        """Clear result cache"""
        self.result_cache.clear()
        logger.info("Retriever cache cleared")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        return {
            'cache_size': len(self.result_cache),
            'enabled': self.cache_results
        }
    
    def set_threshold(self, threshold: float) -> None:
        """Update similarity threshold"""
        if 0 <= threshold <= 1:
            self.similarity_threshold = threshold
            self.clear_cache()
            logger.info(f"Similarity threshold updated to {threshold}")
        else:
            logger.warning(f"Invalid threshold value: {threshold}")
    
    def set_k(self, k: int) -> None:
        """Update default k value"""
        if k > 0:
            self.k = k
            self.clear_cache()
            logger.info(f"Default k updated to {k}")
        else:
            logger.warning(f"Invalid k value: {k}")
    
    def retrieve_ranked_by_relevance(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """Retrieve and rank by relevance score"""
        k = k or self.k
        
        try:
            results = self.retrieve(query, k=k, filters=filters)
            
            ranked_results = sorted(
                results,
                key=lambda x: x['similarity'],
                reverse=True
            )
            
            for i, result in enumerate(ranked_results, 1):
                result['rank'] = i
            
            return ranked_results
            
        except Exception as e:
            logger.error(f"Error in ranked retrieval: {e}")
            return []
    
    def retrieve_with_metadata_filter(
        self,
        query: str,
        metadata_filters: Dict,
        k: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve with metadata-based filtering"""
        k = k or self.k
        
        try:
            raw_results = self.retrieve(query, k=k*2)
            
            filtered_results = []
            for result in raw_results:
                metadata = result.get('metadata', {})
                
                if self._match_metadata(metadata, metadata_filters):
                    filtered_results.append(result)
            
            return filtered_results[:k]
            
        except Exception as e:
            logger.error(f"Error in metadata filtered retrieval: {e}")
            return self.retrieve(query, k=k)
    
    def _match_metadata(self, metadata: Dict, filters: Dict) -> bool:
        """Check if metadata matches filters"""
        for key, value in filters.items():
            if metadata.get(key) != value:
                return False
        return True
    
    def get_retrieval_stats(self) -> Dict:
        """Get retrieval statistics"""
        return {
            'k': self.k,
            'similarity_threshold': self.similarity_threshold,
            'reranking_enabled': self.enable_reranking,
            'cache_enabled': self.cache_results,
            'cache_size': len(self.result_cache)
        }
    
    def retrieve_and_explain(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> Tuple[List[Dict], Dict]:
        """Retrieve documents with explanation"""
        k = k or self.k
        
        try:
            start_time = time.time()
            results = self.retrieve(query, k=k, filters=filters)
            elapsed_time = time.time() - start_time
            
            explanation = {
                'query': query,
                'num_results': len(results),
                'retrieval_time': elapsed_time,
                'k': k,
                'threshold': self.similarity_threshold,
                'average_similarity': (
                    sum(r['similarity'] for r in results) / len(results)
                    if results else 0
                ),
                'sources': list(set(r['source_file'] for r in results))
            }
            
            return results, explanation
            
        except Exception as e:
            logger.error(f"Error in explained retrieval: {e}")
            return [], {}