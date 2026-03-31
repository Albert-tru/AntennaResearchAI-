"""LLM / embedding / reranker adapters for local-first RAG."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from dataclasses import dataclass

from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


def _env_bool(key: str, default: bool = False) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class LLMConfig:
    base_url: str = os.getenv("VLLM_BASE_URL", "http://192.168.16.1:11434")
    api_key: str = os.getenv("VLLM_API_KEY", "EMPTY")
    model: str = os.getenv("VLLM_MODEL", "qwen3-vl:8b")
    temperature: float = float(os.getenv("VLLM_TEMPERATURE", "0.2"))
    max_tokens: int = int(os.getenv("VLLM_MAX_TOKENS", "500"))
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "60"))
    max_retries: int = int(os.getenv("OLLAMA_MAX_RETRIES", "2"))
    retry_backoff_sec: float = float(os.getenv("OLLAMA_RETRY_BACKOFF_SEC", "0.6"))
    max_tokens_ceiling: int = int(os.getenv("VLLM_MAX_TOKENS_CEILING", "2048"))
    ollama_think: bool = _env_bool("OLLAMA_THINK", False)


class LLMClient:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    def _chat_via_ollama_http(self, system_prompt: str, user_prompt: str) -> str:
        """Call Ollama via /api/generate endpoint with retry and fallback."""
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        url = f"{self.config.base_url.rstrip('/')}/api/generate"

        last_error: Exception | None = None
        attempts = max(0, int(self.config.max_retries)) + 1
        num_predict = max(128, int(self.config.max_tokens))
        think_enabled = bool(self.config.ollama_think)

        for attempt in range(1, attempts + 1):
            payload = {
                "model": self.config.model,
                "prompt": full_prompt,
                "stream": False,
                # Prefer direct answers for API stability and lower latency.
                "think": think_enabled,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": num_predict,
                },
            }
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=self.config.ollama_timeout_sec) as response:
                    raw = response.read().decode("utf-8")
                    result = json.loads(raw)

                answer = str(result.get("response", "")).strip()
                if answer:
                    return answer

                thinking = str(result.get("thinking", "")).strip()
                done_reason = str(result.get("done_reason", "")).strip().lower()

                if thinking and think_enabled:
                    logger.warning("Ollama returned thinking-only output; retry with think=false")
                    think_enabled = False
                    continue

                if thinking and done_reason == "length" and num_predict < self.config.max_tokens_ceiling:
                    bumped = min(self.config.max_tokens_ceiling, max(num_predict * 2, 1024))
                    logger.warning(
                        "Ollama returned thinking-only output; bump num_predict %s -> %s and retry",
                        num_predict,
                        bumped,
                    )
                    num_predict = bumped
                    continue

                raise RuntimeError("Ollama returned empty response")
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(
                    "Ollama request failed (attempt %s/%s): %s",
                    attempt,
                    attempts,
                    exc,
                )
                if attempt < attempts:
                    time.sleep(max(0.0, self.config.retry_backoff_sec * attempt))

        logger.error("Ollama request exhausted retries, fallback enabled: %s", last_error)
        return self._keyword_fallback(user_prompt)

    def _keyword_fallback(self, user_prompt: str) -> str:
        """Fallback keyword-based response when HTTP API fails."""
        lines = user_prompt.split("\n")
        question = lines[-1] if lines else ""
        question_lower = question.lower()

        responses = {
            "天线": "天线是发射和接收电磁波的器件，常见类型包括偶极子、喇叭和阵列天线。",
            "参数": "天线常见参数包括增益、方向图、带宽、阻抗匹配和效率。",
            "频率": "工作频率会影响天线尺寸和带宽设计，不同频段对应不同结构方案。",
            "增益": "增益表示天线对信号放大的能力，单位为 dBi。",
            "馈电": "馈电结构负责将信号耦合到辐射单元，常见方式有同轴馈电和微带馈电。",
            "阵列": "天线阵列通过多个单元协同实现波束控制与方向性增强。",
        }

        for keyword, response in responses.items():
            if keyword in question_lower:
                return response

        return "根据当前检索到的资料，暂无法给出高置信答案。请补充更具体的问题或增加可检索文献。"

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        return self._chat_via_ollama_http(system_prompt, user_prompt)


class EmbeddingClient:
    def __init__(self, model_path: str) -> None:
        self.model = SentenceTransformer(model_path)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode([text], normalize_embeddings=True)
        return vector[0].tolist()


class Reranker:
    """Optional FlagEmbedding reranker with graceful fallback."""

    def __init__(self, model_path: str | None = None) -> None:
        self._ranker = None
        if not model_path:
            return
        try:
            from FlagEmbedding import FlagReranker

            self._ranker = FlagReranker(model_path, use_fp16=True)
        except Exception:
            self._ranker = None

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        if self._ranker is None:
            return [0.0 for _ in docs]
        pairs = [[query, d] for d in docs]
        return [float(x) for x in self._ranker.compute_score(pairs)]
