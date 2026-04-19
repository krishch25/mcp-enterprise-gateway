"""
Semantic Caching Layer
======================
Uses Redis + Azure Embeddings to cache semantically similar queries.
If a new prompt is ≥95% similar to a cached prompt, return cached result
instantly, saving API costs and reducing latency.

Architecture:
- Prompt → Embedding → Redis Vector Search → Cache Hit/Miss
- Cache stores: prompt_hash, embedding, response, model, timestamp, token_count
"""

import hashlib
import json
import logging
import time
from typing import Optional, Dict, Any, List, Tuple

import numpy as np

from src.config import get_config

logger = logging.getLogger("ey_mcp.cache")


class SemanticCache:
    """
    Redis-backed semantic cache with cosine similarity matching.

    Uses Azure OpenAI embeddings to convert prompts into vectors,
    then checks Redis for semantically similar cached entries.
    Falls back gracefully if Redis is unavailable.
    """

    def __init__(self):
        self._config = get_config().redis
        self._redis_client = None
        self._embedding_fn = None  # Will be set after client init
        self._connected = False

    async def initialize(self, embedding_fn=None) -> None:
        """
        Initialize the Redis connection and embedding function.

        Args:
            embedding_fn: Async callable that takes text and returns List[float].
                          Typically ResilientAzureClient.create_embedding.
        """
        if not self._config.enabled:
            logger.info("Semantic cache is DISABLED by configuration.")
            return

        self._embedding_fn = embedding_fn

        try:
            import redis.asyncio as redis
            self._redis_client = redis.from_url(
                self._config.url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            # Test connection
            await self._redis_client.ping()
            self._connected = True
            logger.info("Semantic cache connected to Redis at %s", self._config.url)
        except ImportError:
            logger.warning("redis package not installed. Semantic cache disabled. Install with: pip install redis")
            self._connected = False
        except Exception as e:
            logger.warning("Redis connection failed: %s. Cache will operate in pass-through mode.", e)
            self._connected = False

    async def get(self, prompt: str, model: str = "gpt-4o") -> Optional[Dict[str, Any]]:
        """
        Check if a semantically similar prompt has been cached.

        Args:
            prompt: The user's prompt text.
            model: The target model (to ensure cache model-match).

        Returns:
            Cached response dict if found, None otherwise.
        """
        if not self._connected or not self._config.enabled:
            return None

        try:
            # Generate embedding for the incoming prompt
            if self._embedding_fn is None:
                return None

            query_embedding = await self._embedding_fn(prompt)

            # Search for similar cached entries
            cache_key_prefix = "ey_cache:"
            keys = []
            async for key in self._redis_client.scan_iter(match=f"{cache_key_prefix}*"):
                keys.append(key)

            if not keys:
                return None

            best_score = 0.0
            best_entry = None

            for key in keys:
                try:
                    raw = await self._redis_client.get(key)
                    if raw is None:
                        continue
                    entry = json.loads(raw)

                    # Check model match
                    if entry.get("model") != model:
                        continue

                    # Check TTL expiry
                    if time.time() - entry.get("timestamp", 0) > self._config.ttl_seconds:
                        await self._redis_client.delete(key)
                        continue

                    # Compute cosine similarity
                    cached_embedding = entry.get("embedding", [])
                    if not cached_embedding:
                        continue

                    score = self._cosine_similarity(query_embedding, cached_embedding)

                    if score > best_score:
                        best_score = score
                        best_entry = entry

                except (json.JSONDecodeError, KeyError) as e:
                    logger.debug("Skipping malformed cache entry: %s", e)
                    continue

            if best_score >= self._config.similarity_threshold and best_entry:
                logger.info(
                    "Cache HIT | similarity=%.4f (threshold=%.4f) | model=%s | saved_tokens=%d",
                    best_score,
                    self._config.similarity_threshold,
                    model,
                    best_entry.get("token_count", 0),
                )
                return best_entry.get("response")

            logger.debug(
                "Cache MISS | best_similarity=%.4f (threshold=%.4f)",
                best_score,
                self._config.similarity_threshold,
            )
            return None

        except Exception as e:
            logger.warning("Cache lookup error (falling through): %s", e)
            return None

    async def set(
        self,
        prompt: str,
        response: Dict[str, Any],
        model: str = "gpt-4o",
        token_count: int = 0,
    ) -> None:
        """
        Store a prompt-response pair in the semantic cache.

        Args:
            prompt: Original prompt text.
            response: The AI response to cache.
            model: Model used for the response.
            token_count: Token count for cost tracking.
        """
        if not self._connected or not self._config.enabled:
            return

        try:
            if self._embedding_fn is None:
                return

            embedding = await self._embedding_fn(prompt)
            prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:16]

            cache_entry = {
                "prompt_hash": prompt_hash,
                "embedding": embedding,
                "response": response,
                "model": model,
                "token_count": token_count,
                "timestamp": time.time(),
            }

            cache_key = f"ey_cache:{model}:{prompt_hash}"
            await self._redis_client.set(
                cache_key,
                json.dumps(cache_entry, default=str),
                ex=self._config.ttl_seconds,
            )

            logger.debug("Cache SET | key=%s | model=%s | tokens=%d", cache_key, model, token_count)

        except Exception as e:
            logger.warning("Cache write error (non-fatal): %s", e)

    async def clear(self) -> int:
        """Clear all cache entries. Returns count of deleted keys."""
        if not self._connected:
            return 0

        deleted = 0
        async for key in self._redis_client.scan_iter(match="ey_cache:*"):
            await self._redis_client.delete(key)
            deleted += 1

        logger.info("Cache cleared: %d entries removed", deleted)
        return deleted

    async def stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        if not self._connected:
            return {"status": "disconnected"}

        key_count = 0
        async for _ in self._redis_client.scan_iter(match="ey_cache:*"):
            key_count += 1

        return {
            "status": "connected",
            "total_entries": key_count,
            "similarity_threshold": self._config.similarity_threshold,
            "ttl_seconds": self._config.ttl_seconds,
        }

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        a_arr = np.array(a, dtype=np.float32)
        b_arr = np.array(b, dtype=np.float32)

        # Handle dimension mismatch (e.g., different embedding models)
        min_len = min(len(a_arr), len(b_arr))
        a_arr = a_arr[:min_len]
        b_arr = b_arr[:min_len]

        dot_product = np.dot(a_arr, b_arr)
        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(dot_product / (norm_a * norm_b))

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._redis_client is not None:
            await self._redis_client.close()
            self._connected = False
            logger.info("Semantic cache connection closed.")


# Singleton
_cache: Optional[SemanticCache] = None


async def get_cache() -> SemanticCache:
    """Get or create the global cache singleton."""
    global _cache
    if _cache is None:
        _cache = SemanticCache()
    return _cache
