from __future__ import annotations

import math
from typing import Any

from google import genai
from google.genai import types

from .config import Settings
from .prompting import PromptComponents


class GeminiProvider:
    """Google Gen AI adapter for embeddings and JSON-formatted generation."""

    def __init__(self, settings: Settings) -> None:
        if not settings.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")
        self._settings = settings
        self._client: Any = genai.Client(
            api_key=settings.api_key,
            http_options=types.HttpOptions(timeout=settings.gemini_timeout_ms),
        )

    def embed_texts(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        """Embed bounded batches and preserve input order after vector validation."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        batch_size = self._settings.embedding_batch_size
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._client.models.embed_content(
                model=self._settings.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self._settings.embedding_dimensions,
                ),
            )
            embeddings = getattr(response, "embeddings", None)
            if embeddings is None or len(embeddings) != len(batch):
                raise RuntimeError("Gemini returned an unexpected number of embeddings")

            batch_vectors: list[list[float]] = []
            for embedding in embeddings:
                values = getattr(embedding, "values", None)
                if values is None:
                    raise RuntimeError("Gemini returned an embedding without values")
                try:
                    vector = [float(value) for value in values]
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Gemini returned non-numeric embedding values") from exc
                if len(vector) != self._settings.embedding_dimensions:
                    raise RuntimeError(
                        f"Expected {self._settings.embedding_dimensions} dimensions, "
                        f"got {len(vector)}"
                    )
                if not all(math.isfinite(value) for value in vector):
                    raise RuntimeError("Gemini returned non-finite embedding values")
                batch_vectors.append(vector)
            vectors.extend(batch_vectors)

        return vectors

    def generate_json(self, prompt: PromptComponents) -> str:
        """Generate JSON-mode text from separate instruction, data, and output components."""
        system_instruction = f"{prompt.system_instruction}\n\n{prompt.output_contract}"
        response = self._client.models.generate_content(
            model=self._settings.generation_model,
            contents=prompt.user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=1200,
            ),
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Gemini returned an empty generation")
        return text
