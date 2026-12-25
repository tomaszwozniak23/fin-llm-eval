"""Model provider adapters with sampling temperature and per-trial seed support."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import urllib.request
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from fin_llm_eval.schema import EvalTask

SYSTEM_PROMPT = (
    "You are a quantitative financial analyst. Solve the problem accurately and return "
    'ONLY a valid JSON object with keys "reasoning" (concise step-by-step math) and '
    '"final_answer" (a single finite number matching the requested unit).'
)


class LLMProvider(Protocol):
    """Minimal provider interface for pluggable LLM evaluation."""

    name: str

    def generate(self, prompt: str, task_id: str) -> str: ...


def invoke_provider(
    provider: LLMProvider,
    prompt: str,
    task_id: str,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> str:
    """Invoke provider.generate, forwarding temperature and seed when supported."""
    sig = inspect.signature(provider.generate)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if accepts_var_kw or "temperature" in params:
        kwargs["temperature"] = temperature
    if accepts_var_kw or "seed" in params:
        kwargs["seed"] = seed
    return provider.generate(prompt, task_id, **kwargs)


class MockProvider:
    """Deterministic offline provider simulating realistic LLM failure profiles."""

    def __init__(
        self,
        tasks: Sequence[EvalTask],
        profile: Literal["perfect", "strong", "mid", "weak"] = "strong",
    ) -> None:
        self.name = f"mock-{profile}"
        self._profile = profile
        self._by_id = {task.id: task for task in tasks}

    def generate(
        self,
        prompt: str,
        task_id: str,
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        del prompt, temperature, seed
        task = self._by_id[task_id]
        concepts = " ".join(group[0] for group in task.concept_groups)
        good_reasoning = f"Applied {concepts} accurately to compute {task.unit}."

        if self._profile == "perfect":
            return json.dumps(
                {"reasoning": good_reasoning, "final_answer": task.expected_value}
            )

        if self._profile == "strong":
            if task_id == "FIN-003":
                return json.dumps(
                    {
                        "reasoning": good_reasoning,
                        "final_answer": round(task.expected_value / 1000.0, 2),
                    }
                )
            if task_id == "FIN-014":
                return json.dumps(
                    {"reasoning": "Divided net income by 12M shares.", "final_answer": 4.17}
                )
            if not task_id.startswith("FIN-"):
                bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:4], 16) % 10
                if bucket == 0:
                    return json.dumps(
                        {
                            "reasoning": good_reasoning,
                            "final_answer": round(task.expected_value * 0.01, 4),
                        }
                    )
            return json.dumps(
                {"reasoning": good_reasoning, "final_answer": task.expected_value}
            )

        if self._profile == "mid":
            if task_id in {"FIN-003", "FIN-008"}:
                scale = 0.001 if task_id == "FIN-003" else 100.0
                return json.dumps(
                    {
                        "reasoning": good_reasoning,
                        "final_answer": round(task.expected_value * scale, 4),
                    }
                )
            if task_id == "FIN-006":
                return json.dumps(
                    {"reasoning": good_reasoning, "final_answer": -task.expected_value}
                )
            if task_id in {"FIN-009", "FIN-014"}:
                return json.dumps(
                    {
                        "reasoning": "Approximated linearly.",
                        "final_answer": round(task.expected_value * 1.25, 2),
                    }
                )
            if task_id == "FIN-013":
                return json.dumps(
                    {"reasoning": "Used formula directly.", "final_answer": task.expected_value}
                )
            if not task_id.startswith("FIN-"):
                bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:4], 16) % 5
                if bucket == 0:
                    return json.dumps(
                        {"reasoning": good_reasoning, "final_answer": -task.expected_value}
                    )
                if bucket == 1:
                    return json.dumps(
                        {
                            "reasoning": "Rough estimate.",
                            "final_answer": round(task.expected_value * 1.22, 2),
                        }
                    )
            return json.dumps(
                {"reasoning": good_reasoning, "final_answer": task.expected_value}
            )

        if task_id == "FIN-001":
            return "The enterprise value is approximately 1550 million USD."
        if task_id in {"FIN-003", "FIN-002", "FIN-008"}:
            return json.dumps(
                {
                    "reasoning": good_reasoning,
                    "final_answer": round(task.expected_value * 0.01, 4),
                }
            )
        if task_id in {"FIN-006", "FIN-010"}:
            return json.dumps(
                {"reasoning": good_reasoning, "final_answer": -task.expected_value}
            )
        if task_id in {"FIN-004", "FIN-005", "FIN-009", "FIN-013", "FIN-014"}:
            return json.dumps(
                {
                    "reasoning": "Estimated via standard heuristic.",
                    "final_answer": round(task.expected_value * 1.18, 2),
                }
            )
        if not task_id.startswith("FIN-"):
            bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:4], 16) % 3
            if bucket == 0:
                return "Unstructured prose answer without JSON."
            if bucket == 1:
                return json.dumps(
                    {
                        "reasoning": "Approximated.",
                        "final_answer": round(task.expected_value * 1.35, 2),
                    }
                )
        return json.dumps(
            {"reasoning": good_reasoning, "final_answer": task.expected_value}
        )


class StochasticMockProvider:
    """Seeded stochastic provider for testing pass@k vs pass^k consistency."""

    def __init__(
        self,
        tasks: Sequence[EvalTask],
        *,
        name: str = "mock-stochastic",
        pass_prob: float = 0.75,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= pass_prob <= 1.0):
            raise ValueError("pass_prob must lie in [0.0, 1.0].")
        self.name = name
        self._pass_prob = pass_prob
        self._base_seed = seed
        self._by_id = {task.id: task for task in tasks}
        self._rng = random.Random(seed)

    def generate(
        self,
        prompt: str,
        task_id: str,
        *,
        temperature: float = 0.7,
        seed: int | None = None,
    ) -> str:
        del prompt
        task = self._by_id[task_id]
        concepts = " ".join(group[0] for group in task.concept_groups)
        good_reasoning = f"Applied {concepts} accurately to compute {task.unit}."

        if temperature == 0.0:
            key = f"{self._base_seed}:{task_id}:greedy"
            draw = random.Random(key).random()
        elif seed is not None:
            key = f"{self._base_seed}:{task_id}:{seed}"
            draw = random.Random(key).random()
        else:
            draw = self._rng.random()

        if draw <= self._pass_prob:
            return json.dumps({"reasoning": good_reasoning, "final_answer": task.expected_value})
        return json.dumps(
            {
                "reasoning": good_reasoning,
                "final_answer": round(task.expected_value * 1.25 + 1.0, 3),
            }
        )


class OllamaProvider:
    """Zero-dependency HTTP adapter for local Ollama inference."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        temperature: float = 0.0,
    ) -> None:
        self.name = f"ollama/{model}"
        self._model = model
        self._url = f"{base_url.rstrip('/')}/api/generate"
        self._timeout = timeout
        self._default_temperature = temperature

    def build_payload(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Construct Ollama /api/generate JSON payload with temperature and optional seed."""
        temp = self._default_temperature if temperature is None else float(temperature)
        options: dict[str, Any] = {"temperature": temp}
        if seed is not None:
            options["seed"] = int(seed)
        return {
            "model": self._model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": options,
        }

    def generate(
        self,
        prompt: str,
        task_id: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        del task_id
        body = json.dumps(
            self.build_payload(prompt, temperature=temperature, seed=seed)
        ).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload: Any = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("response", "")) if isinstance(payload, dict) else ""


class OpenAICompatibleProvider:
    """Adapter for OpenAI, OpenRouter, Groq, or vLLM chat completion APIs."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        temperature: float = 0.0,
    ) -> None:
        resolved_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not resolved_key:
            raise ValueError("API key required via api_key argument or OPENAI_API_KEY env.")
        self.name = f"openai/{model}"
        self._model = model
        self._api_key = resolved_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout
        self._default_temperature = temperature

    def build_payload(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Construct OpenAI-compatible chat completion JSON payload."""
        temp = self._default_temperature if temperature is None else float(temperature)
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": temp,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if seed is not None:
            payload["seed"] = int(seed)
        return payload

    def generate(
        self,
        prompt: str,
        task_id: str,
        *,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        del task_id
        body = json.dumps(
            self.build_payload(prompt, temperature=temperature, seed=seed)
        ).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload: Any = json.loads(resp.read().decode("utf-8"))
        if not isinstance(payload, dict):
            return ""
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        return str(message.get("content", "")) if isinstance(message, dict) else ""
