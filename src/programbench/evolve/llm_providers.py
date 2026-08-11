from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMProvider:
    name: str
    model: str
    base_url: str
    api_key_env: str
    mini_model: str
    mini_model_class: str


def resolve_provider(
    model: str,
    model_class: str = "auto",
    alternative_base_url: str = "http://34.219.48.56:8080/api/v1",
    alternative_api_key_env: str = "ALTERNATIVE_API_KEY",
) -> LLMProvider | None:
    if model.startswith("openrouter/"):
        name = model.removeprefix("openrouter/")
        return LLMProvider(
            name="openrouter",
            model=name,
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            mini_model=name,
            mini_model_class="openrouter" if model_class == "auto" else model_class,
        )
    if model.startswith("alternative/"):
        name = model.removeprefix("alternative/")
        return LLMProvider(
            name="alternative",
            model=name,
            base_url=alternative_base_url.rstrip("/"),
            api_key_env=alternative_api_key_env,
            mini_model=f"openai/{name}",
            mini_model_class="litellm" if model_class == "auto" else model_class,
        )
    return None


def provider_env(provider: LLMProvider | None) -> dict[str, str]:
    if not provider or provider.name != "alternative":
        return {}
    return {
        "OPENAI_API_KEY": os.environ[provider.api_key_env],
        "OPENAI_API_BASE": provider.base_url,
    }


def chat_completion(
    provider: LLMProvider,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 16384,
    timeout: int = 60,
) -> str:
    return chat_completion_with_usage(provider, messages, temperature, top_p, max_tokens, timeout)[0]


def chat_completion_with_usage(
    provider: LLMProvider,
    messages: list[dict[str, str]],
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 16384,
    timeout: int = 60,
) -> tuple[str, dict]:
    request = urllib.request.Request(
        f"{provider.base_url}/chat/completions",
        data=json.dumps(
            {
                "model": provider.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {os.environ[provider.api_key_env]}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode() or "{}")
    choices = data.get("choices", [])
    return (choices[0].get("message", {}).get("content", "") if choices else ""), data.get("usage", {})
