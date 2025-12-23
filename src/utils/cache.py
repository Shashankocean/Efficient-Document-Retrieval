"""
Cache Module
Handles in-memory caching for RAG system
"""

import logging
import time
import json
import hashlib
from typing import Any, Optional, Dict, List
from datetime import datetime, timedelta
from collections import OrderedDict
import threading

logger = logging.getLogger(__name__)


class CacheEntry:
    """Represents a cache entry with metadata"""
    
    def __init__(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict] = None
    ):
        self.key = key
        self.value = value
        self.created_at = time.time()
        self.last_accessed = time.time()
        self.ttl = ttl
        self.access_count = 0
        self.metadata = metadata or {}
    
    def is_expired(self) -> bool:
        """Check if cache entry is expired"""
        if self.ttl is None:
            return False
        
        elapsed = time.time() - self.created_at
        return elapsed > self.ttl
    
    def access(self) -> Any:
        """Mark entry as accessed"""
        self.last_accessed = time.time()
        self.access_count += 1
        return self.value
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'key': self.key,
            'created_at': datetime.fromtimestamp(self.created_at).isoformat(),
            'last_accessed': datetime.fromtimestamp(self.last_accessed).isoformat(),
            'access_count': self.access_count,
            'ttl': self.ttl,
            'size': len(str(self.value))
        }


class Cache:
    """In-memory cache with TTL and LRU eviction"""
    
    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: Optional[int] = 3600,
        eviction_policy: str = "lru"
    ):
        """
        Initialize cache
        
        Args:
            max_size: Maximum number of entries
            default_ttl: Default time-to-live in seconds
            eviction_policy: Eviction policy (lru, lfu, fifo)
        """
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.eviction_policy = eviction_policy
        self.cache = OrderedDict()
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        
        logger.info(
            f"Cache initialized: max_size={max_size}, "
            f"default_ttl={default_ttl}, eviction_policy={eviction_policy}"
        )
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None
        """
        with self.lock:
            if key not in self.cache:
                self.misses += 1
                logger.debug(f"Cache miss for key: {key}")
                return None
            
            entry = self.cache[key]
            
            if entry.is_expired():
                del self.cache[key]
                self.misses += 1
                logger.debug(f"Cache entry expired: {key}")
                return None
            
            value = entry.access()
            
            if self.eviction_policy == "lru":
                self.cache.move_to_end(key)
            
            self.hits += 1
            logger.debug(f"Cache hit for key: {key}")
            return value
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Set value in cache
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
            metadata: Optional metadata
        """
        with self.lock:
            ttl = ttl or self.default_ttl
            
            if key in self.cache:
                del self.cache[key]
            
            entry = CacheEntry(key, value, ttl, metadata)
            self.cache[key] = entry
            
            if len(self.cache) > self.max_size:
                self._evict()
            
            logger.debug(f"Cache set for key: {key} with ttl: {ttl}")
    
    def delete(self, key: str) -> bool:
        """
        Delete value from cache
        
        Args:
            key: Cache key
            
        Returns:
            True if deleted, False if not found
        """
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                logger.debug(f"Cache delete for key: {key}")
                return True
            
            logger.debug(f"Cache key not found for deletion: {key}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists in cache"""
        with self.lock:
            if key not in self.cache:
                return False
            
            if self.cache[key].is_expired():
                del self.cache[key]
                return False
            
            return True
    
    def clear(self) -> None:
        """Clear all cache entries"""
        with self.lock:
            self.cache.clear()
            self.hits = 0
            self.misses = 0
            logger.info("Cache cleared")
    
    def _evict(self) -> None:
        """Evict entry based on policy"""
        if self.eviction_policy == "lru":
            key, entry = self.cache.popitem(last=False)
            logger.debug(f"Cache evicted (LRU): {key}")
        
        elif self.eviction_policy == "lfu":
            key = min(
                self.cache.keys(),
                key=lambda k: self.cache[k].access_count
            )
            del self.cache[key]
            logger.debug(f"Cache evicted (LFU): {key}")
        
        elif self.eviction_policy == "fifo":
            key = min(
                self.cache.keys(),
                key=lambda k: self.cache[k].created_at
            )
            del self.cache[key]
            logger.debug(f"Cache evicted (FIFO): {key}")
    
    def cleanup_expired(self) -> int:
        """Remove expired entries"""
        with self.lock:
            expired_keys = [
                key for key, entry in self.cache.items()
                if entry.is_expired()
            ]
            
            for key in expired_keys:
                del self.cache[key]
            
            logger.debug(f"Cleaned up {len(expired_keys)} expired entries")
            return len(expired_keys)
    
    def get_stats(self) -> Dict:
        """Get cache statistics"""
        with self.lock:
            total = self.hits + self.misses
            hit_rate = (self.hits / total * 100) if total > 0 else 0
            
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'hits': self.hits,
                'misses': self.misses,
                'total_requests': total,
                'hit_rate': f"{hit_rate:.2f}%",
                'eviction_policy': self.eviction_policy
            }
    
    def get_keys(self) -> List[str]:
        """Get all cache keys"""
        with self.lock:
            return list(self.cache.keys())
    
    def get_size(self) -> int:
        """Get current cache size"""
        with self.lock:
            return len(self.cache)
    
    def get_memory_usage(self) -> int:
        """Estimate memory usage in bytes"""
        with self.lock:
            total_size = 0
            for entry in self.cache.values():
                total_size += len(str(entry.value).encode('utf-8'))
            return total_size
    
    def get_entry_info(self, key: str) -> Optional[Dict]:
        """Get entry information"""
        with self.lock:
            if key not in self.cache:
                return None
            
            entry = self.cache[key]
            return entry.to_dict()
    
    def mget(self, keys: List[str]) -> Dict[str, Any]:
        """Get multiple values"""
        with self.lock:
            results = {}
            for key in keys:
                value = self.get(key)
                if value is not None:
                    results[key] = value
            return results
    
    def mset(self, items: Dict[str, Any], ttl: Optional[int] = None) -> None:
        """Set multiple values"""
        with self.lock:
            for key, value in items.items():
                self.set(key, value, ttl)
    
    def increment(self, key: str, amount: int = 1) -> Optional[int]:
        """Increment numeric value"""
        with self.lock:
            value = self.get(key)
            
            if value is None:
                new_value = amount
            else:
                new_value = value + amount
            
            self.set(key, new_value)
            return new_value
    
    def decrement(self, key: str, amount: int = 1) -> Optional[int]:
        """Decrement numeric value"""
        return self.increment(key, -amount)
    
    def append(self, key: str, value: str) -> Optional[str]:
        """Append to string value"""
        with self.lock:
            current = self.get(key)
            
            if current is None:
                new_value = value
            else:
                new_value = current + value
            
            self.set(key, new_value)
            return new_value


class QueryCache(Cache):
    """Specialized cache for query results"""
    
    def __init__(
        self,
        max_size: int = 500,
        default_ttl: int = 3600
    ):
        super().__init__(max_size, default_ttl, "lru")
        self.query_count = {}
    
    def cache_query_result(
        self,
        query: str,
        result: Any,
        ttl: Optional[int] = None
    ) -> None:
        """Cache query result"""
        query_hash = self._hash_query(query)
        
        self.query_count[query_hash] = self.query_count.get(query_hash, 0) + 1
        
        metadata = {
            'query': query,
            'query_hash': query_hash,
            'cached_at': datetime.now().isoformat()
        }
        
        self.set(query_hash, result, ttl, metadata)
    
    def get_query_result(self, query: str) -> Optional[Any]:
        """Get cached query result"""
        query_hash = self._hash_query(query)
        return self.get(query_hash)
    
    def _hash_query(self, query: str) -> str:
        """Hash query for cache key"""
        return hashlib.md5(query.encode()).hexdigest()
    
    def get_popular_queries(self, limit: int = 10) -> List[tuple]:
        """Get most popular cached queries"""
        return sorted(
            self.query_count.items(),
            key=lambda x: x[1],
            reverse=True
        )[:limit]


class EmbeddingCache(Cache):
    """Specialized cache for embeddings"""
    
    def __init__(
        self,
        max_size: int = 10000,
        default_ttl: int = 86400
    ):
        super().__init__(max_size, default_ttl, "lfu")
    
    def cache_embedding(
        self,
        text: str,
        embedding: List[float],
        model: str = "default"
    ) -> None:
        """Cache embedding"""
        cache_key = self._create_embedding_key(text, model)
        
        metadata = {
            'text': text,
            'model': model,
            'embedding_dim': len(embedding),
            'cached_at': datetime.now().isoformat()
        }
        
        self.set(cache_key, embedding, metadata=metadata)
    
    def get_embedding(self, text: str, model: str = "default") -> Optional[List[float]]:
        """Get cached embedding"""
        cache_key = self._create_embedding_key(text, model)
        return self.get(cache_key)
    
    def _create_embedding_key(self, text: str, model: str) -> str:
        """Create cache key for embedding"""
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return f"embedding:{model}:{text_hash}"
    
    def batch_cache_embeddings(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        model: str = "default"
    ) -> None:
        """Cache multiple embeddings"""
        for text, embedding in zip(texts, embeddings):
            self.cache_embedding(text, embedding, model)


class DocumentCache(Cache):
    """Specialized cache for document chunks"""
    
    def __init__(
        self,
        max_size: int = 5000,
        default_ttl: int = 7200
    ):
        super().__init__(max_size, default_ttl, "lru")
    
    def cache_document(
        self,
        chunk_id: str,
        content: str,
        source: str,
        metadata: Optional[Dict] = None
    ) -> None:
        """Cache document chunk"""
        document_data = {
            'content': content,
            'source': source,
            'metadata': metadata or {},
            'cached_at': datetime.now().isoformat()
        }
        
        self.set(f"doc:{chunk_id}", document_data)
    
    def get_document(self, chunk_id: str) -> Optional[Dict]:
        """Get cached document"""
        return self.get(f"doc:{chunk_id}")
    
    def cache_search_results(
        self,
        query: str,
        results: List[Dict],
        ttl: Optional[int] = None
    ) -> None:
        """Cache search results"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        cache_key = f"search:{query_hash}"
        
        metadata = {
            'query': query,
            'result_count': len(results),
            'cached_at': datetime.now().isoformat()
        }
        
        self.set(cache_key, results, ttl, metadata)
    
    def get_search_results(self, query: str) -> Optional[List[Dict]]:
        """Get cached search results"""
        query_hash = hashlib.md5(query.encode()).hexdigest()
        return self.get(f"search:{query_hash}")


class CacheManager:
    """Manager for multiple caches"""
    
    def __init__(self):
        self.caches = {}
        self.locks = {}
    
    def register_cache(
        self,
        name: str,
        cache: Cache
    ) -> None:
        """Register a cache"""
        self.caches[name] = cache
        self.locks[name] = threading.RLock()
        logger.info(f"Cache registered: {name}")
    
    def get_cache(self, name: str) -> Optional[Cache]:
        """Get registered cache"""
        return self.caches.get(name)
    
    def clear_all(self) -> None:
        """Clear all caches"""
        for cache in self.caches.values():
            cache.clear()
        logger.info("All caches cleared")
    
    def get_all_stats(self) -> Dict[str, Dict]:
        """Get statistics for all caches"""
        stats = {}
        for name, cache in self.caches.items():
            stats[name] = cache.get_stats()
        return stats
    
    def cleanup_all_expired(self) -> int:
        """Clean expired entries from all caches"""
        total_cleaned = 0
        for cache in self.caches.values():
            total_cleaned += cache.cleanup_expired()
        return total_cleaned