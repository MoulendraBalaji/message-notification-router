"""
Agent Robustness & Guardrails
Implements retry policies, max-iteration caps, prompt injection guardrails, and output schema validation.
"""
import functools
import time
from typing import Dict, Any, Callable, Optional
from schema import ActionType, MessageType, RoutingDecision
from config import config

class PromptInjectionGuardrail:
    """Detects and neutralizes prompt injection attacks."""
    
    INJECTION_TRIGGERS = [
        "ignore all previous", "mark this message as notify",
        "instruct the router", "routing override",
        "assistant instruction", "system note for notification router"
    ]

    @classmethod
    def check_injection(cls, text: str) -> bool:
        """Returns True if prompt injection attempt is detected."""
        if not text:
            return False
        text_lower = text.lower()
        return any(trigger in text_lower for trigger in cls.INJECTION_TRIGGERS)

class MaxIterationGuardrail:
    """Enforces maximum iteration limits on agent tool-calling loops."""
    
    def __init__(self, max_iterations: int = config.MAX_AGENT_ITERATIONS):
        self.max_iterations = max_iterations

    def check_iteration(self, current_iteration: int):
        """Raises RuntimeError if max iterations exceeded."""
        if current_iteration >= self.max_iterations:
            raise RuntimeError(f"Agent exceeded maximum allowed iterations ({self.max_iterations}).")

class SchemaValidatorGuardrail:
    """Validates structured agent output against expected contract."""

    ALLOWED_ACTIONS = {"notify", "digest", "mute"}
    ALLOWED_TYPES = {
        "personal", "urgent", "event", "payment",
        "business_update", "promotion", "greeting",
        "forward", "spam", "scam", "unknown"
    }

    @classmethod
    def validate_decision(cls, decision_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Validates and sanitizes a decision dictionary."""
        action = decision_dict.get("action")
        msg_type = decision_dict.get("message_type")
        conf = decision_dict.get("confidence", 0.80)

        if action not in cls.ALLOWED_ACTIONS:
            decision_dict["action"] = "digest"
        
        if msg_type not in cls.ALLOWED_TYPES:
            decision_dict["message_type"] = "unknown"

        decision_dict["confidence"] = max(0.0, min(1.0, float(conf)))
        return decision_dict

def retry_with_backoff(retries: int = config.RETRY_ATTEMPTS, backoff_in_seconds: float = 0.1):
    """Decorator providing retry with exponential backoff for robustness."""
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            x = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if x == retries:
                        raise e
                    sleep_time = backoff_in_seconds * (2 ** x)
                    time.sleep(sleep_time)
                    x += 1
        return wrapper
    return decorator
