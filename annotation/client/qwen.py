import json
import logging
import time
from pathlib import Path

import openai

from .api_client import VLLMClient

logger = logging.getLogger(__name__)

# annotation/client/qwen.py → annotation/prompts/
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_schema(prompt_filename: str) -> dict | None:
    """Load schema.json co-located with the prompt file, or return None."""
    schema_path = (_PROMPTS_DIR / prompt_filename).parent / "schema.json"
    if not schema_path.exists():
        return None
    with open(schema_path) as f:
        return json.load(f)


class InvalidResponseError(ValueError):
    """The response is unusable: cut off at the token limit, or not valid JSON.

    `metrics` holds the request's wall time and token counts, which callers would
    otherwise lose with the failed prediction.
    """

    def __init__(self, metrics: dict, message: str):
        super().__init__(message)
        self.metrics = metrics


class QwenInference:
    """Qwen VLM client using the OpenAI-compatible Chat Completions API.

    Connects to a local vLLM server (see server/ for the serving setup).
    Supports images (base64 or data URIs), an optional text prompt, and structured
    JSON output via response_format when a schema.json exists next to the prompt.
    """

    def __init__(self, cfg):
        prompt_path = _PROMPTS_DIR / cfg.system_prompt_filename
        with open(prompt_path) as f:
            self.prompt = f.read()

        self.api = VLLMClient(cfg.server_url)
        self.model_name = cfg.model
        self.detail_mode = cfg.detail_mode
        self.temperature = cfg.temperature
        self.enable_thinking = cfg.enable_thinking
        self.max_tokens = getattr(cfg, "max_tokens", None)  # None: up to the context limit

        schema = _load_schema(cfg.system_prompt_filename)
        self.json_mode = schema is not None
        if self.json_mode:
            self.response_format = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema},
            }
            logger.info("Structured output enabled via json_schema response_format (schema: %s)",
                        (_PROMPTS_DIR / cfg.system_prompt_filename).parent / "schema.json")
        else:
            self.response_format = None
            logger.info("No schema found; responses will be plain text")

        self.request_counter = 0

    # ------------------------------------------------------------------
    # Message building
    # ------------------------------------------------------------------

    def _build_messages(self, images: list[str], text: str | None = None) -> list:
        """Build the messages list for a Chat Completions request.

        images: base64 strings or full data URIs (data:<mime>;base64,...).
            Bare base64 strings are assumed to be JPEG.
        text: optional text appended as the last user content item.
        """
        user_content = []
        for img in images:
            if not img.startswith(("data:", "http://", "https://")):
                img = f"data:image/jpeg;base64,{img}"
            user_content.append({
                "type": "image_url",
                "image_url": {"url": img, "detail": self.detail_mode},
            })
        if text:
            user_content.append({"type": "text", "text": text})

        return [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": user_content},
        ]

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def predict_async(self, images: list[str],
                            text: str | None = None) -> tuple[dict | str, dict]:
        """Run inference on a list of images with an optional text prompt.

        Requires a running event loop (call from async code, e.g. under asyncio.run).

        Args:
            images: base64-encoded image strings or data URIs.
            text: optional text appended to the user message (e.g. a question).

        Returns:
            (prediction, metrics). The prediction is the parsed dict when a schema is
            loaded, else the raw content string. The metrics belong to this request
            alone: they are returned rather than stored on the instance, which
            concurrent requests share.

        Raises:
            InvalidResponseError: a schema is loaded but the response is not valid
                JSON; its `metrics` attribute holds this request's metrics.
            openai.OpenAIError: the request failed (after retries for network errors).
        """
        self.request_counter += 1
        request_id = self.request_counter

        messages = self._build_messages(images, text)
        extra_body: dict = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
        kwargs = dict(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            extra_body=extra_body,
        )
        if self.response_format:
            kwargs["response_format"] = self.response_format
        if self.max_tokens is not None:
            kwargs["max_tokens"] = int(self.max_tokens)

        t0 = time.perf_counter()
        try:
            response = await self.api.call_with_retries_async(
                self.api.async_client.chat.completions.create, **kwargs
            )
        except openai.APIStatusError as e:
            logger.error("Request %d failed after retries: %s", request_id, e)
            raise
        elapsed = time.perf_counter() - t0

        metrics = self._metrics(response, elapsed, request_id)
        return self._parse_content(response, metrics), metrics

    def _metrics(self, response, elapsed: float, request_id: int) -> dict:
        """Wall time and token counts of one request; also logged."""
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        metrics = {
            "wall_time_s": round(elapsed, 3),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": (
                round(completion_tokens / elapsed, 1)
                if completion_tokens and elapsed > 0 else None
            ),
        }
        logger.info(
            "Request %d | %.1fs | prompt=%s comp=%s tok/s=%s",
            request_id,
            elapsed,
            prompt_tokens,
            completion_tokens,
            metrics["tokens_per_sec"],
        )
        return metrics

    def _parse_content(self, response, metrics: dict) -> dict | str:
        """Return the parsed JSON when a schema is loaded, else the raw content.

        A response cut off at max_tokens or the context limit (finish_reason
        "length") is incomplete: schema enforcement only constrains the tokens that
        were generated. Raise so callers record an error, with the request's metrics,
        instead of a partial annotation.
        """
        choice = response.choices[0]
        content = choice.message.content
        if choice.finish_reason == "length":
            raise InvalidResponseError(
                metrics,
                f"Response cut off at the token limit (finish_reason=length, "
                f"completion_tokens={getattr(response.usage, 'completion_tokens', None)})"
            )
        if not self.response_format:
            return content
        try:
            return json.loads(content or "")
        except json.JSONDecodeError as e:
            logger.debug("Invalid JSON response: %r", content)
            raise InvalidResponseError(
                metrics,
                f"Response is not valid JSON (finish_reason={choice.finish_reason}, "
                f"completion_tokens={getattr(response.usage, 'completion_tokens', None)}): {e}"
            ) from e
