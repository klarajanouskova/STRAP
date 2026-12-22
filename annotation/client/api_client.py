"""vLLM local server client with retry logic."""

import asyncio
import logging
import os
import random

import httpx
from openai import APIConnectionError, AsyncOpenAI, RateLimitError

logger = logging.getLogger(__name__)


class VLLMClient:
    """Thin wrapper around the async OpenAI client connecting to a local vLLM server.

    Retries rate limits and network failures. APIConnectionError covers both an
    unreachable server (refused connection, e.g. while it restarts) and timeouts
    (APITimeoutError is a subclass).

    Sends the key from the VLLM_API_KEY environment variable, the same variable the
    vLLM server reads for its --api-key. Unset, it sends a dummy key, which a server
    started without a key accepts.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        *,
        max_retries: int = 6,
        retry_delay: float = 2.0,
    ):
        self.async_client = AsyncOpenAI(
            api_key=os.environ.get("VLLM_API_KEY") or "EMPTY",
            base_url=base_url,
            http_client=httpx.AsyncClient(timeout=600.0),
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    async def call_with_retries_async(self, func, *args, **kwargs):
        """Await *func* with retries on rate-limit and transient network errors.

        Sleeps with asyncio.sleep, so the event loop stays free between attempts.
        """
        attempt = 0
        last_exc: Exception | None = None
        while attempt <= self.max_retries:
            try:
                return await func(*args, **kwargs)
            except (RateLimitError, APIConnectionError, httpx.HTTPError, ConnectionError) as e:
                last_exc = e
                sleep_s = self.retry_delay + random.uniform(0, 0.5)
                logger.warning(
                    "Request failed on attempt %d/%d: %s. Retrying in %.2fs...",
                    attempt + 1, self.max_retries + 1, e, sleep_s,
                )
                await asyncio.sleep(sleep_s)
                attempt += 1
        assert last_exc is not None
        raise last_exc
