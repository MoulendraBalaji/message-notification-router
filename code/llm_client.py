"""
Model-Backed Classification Client
----------------------------------
Optional LLM classifier used when an API key is configured. It verifies and
refines the rule pipeline's decision into the final structured routing output.
When no key is present, the provider call fails, or the model reply cannot be
parsed into the routing contract, the caller falls back to the deterministic
rule-based decision.

Secrets handling:
  - The key is read only from the environment via ``config`` (which sources the
    gitignored ``.env``) and is sent only in the Authorization / x-api-key
    header of the configured provider endpoint.
  - The key is never logged, printed, or written to any file.
"""
import json
import os
import re
import urllib.request
from typing import Dict, Any, Optional

from config import config
from guardrails import SchemaValidatorGuardrail

LLM_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "endpoint": "https://api.openai.com/v1/chat/completions",
        "default_model": "gpt-4o-mini",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "build_body": lambda messages, model: {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        "parse": lambda data: data["choices"][0]["message"]["content"],
    },
    "anthropic": {
        "endpoint": "https://api.anthropic.com/v1/messages",
        "default_model": "claude-3-5-haiku-20241022",
        "headers": lambda key: {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        "build_body": lambda messages, model: {
            "model": model,
            "max_tokens": 700,
            "temperature": 0.2,
            "system": messages[0]["content"],
            "messages": messages[1:],
        },
        "parse": lambda data: "".join(
            block.get("text", "") for block in data.get("content", [])
        ),
    },
}


def _detect_provider() -> Optional[str]:
    """Pick the provider from whichever key is present in the environment."""
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def _parse_json_decision(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object, tolerating markdown fences around it."""
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            return None
    return None


class LLMClassifier:
    """Thin OpenAI/Anthropic chat-completions wrapper for routing decisions.

    Uses only the Python standard library (``urllib``) so the submission runs
    without extra dependencies. Any failure is surfaced as ``None`` so the
    orchestrator keeps the deterministic rule decision.
    """

    def __init__(self, model: Optional[str] = None, timeout: float = 30.0):
        self.provider = _detect_provider()
        self.model = model or os.getenv("LLM_MODEL") or ""
        self.timeout = timeout

    @property
    def available(self) -> bool:
        """True only when a provider key is configured and loadable."""
        if self.provider is None or not config.is_api_available():
            return False
        return bool(config.API_KEY and config.API_KEY.strip())

    def classify(self, system_prompt: str, user_payload: str) -> Optional[Dict[str, Any]]:
        """Ask the model to classify and return a schema-validated decision.

        Returns ``None`` on missing key, provider/network error, bad HTTP
        status, unparseable reply, or schema-invalid output so callers can
        fall back to the rule-based decision.
        """
        if not self.available:
            return None

        provider = LLM_PROVIDERS[self.provider]
        model = self.model or provider["default_model"]
        key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ]
        body = provider["build_body"](messages, model)
        headers = {"content-type": "application/json", **provider["headers"](key)}

        try:
            req = urllib.request.Request(
                provider["endpoint"],
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            content = provider["parse"](data)
        except Exception:
            return None

        decision = _parse_json_decision(content)
        if decision is None:
            return None
        return SchemaValidatorGuardrail.validate_decision(decision)
