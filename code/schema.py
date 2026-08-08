"""
Data Models & Schema Definitions
Defines strict type hints and structured output schemas for multi-agent execution.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Literal, Any

ActionType = Literal["notify", "digest", "mute"]
MessageType = Literal[
    "personal", "urgent", "event", "payment",
    "business_update", "promotion", "greeting",
    "forward", "spam", "scam", "unknown"
]

@dataclass
class ToolCallRequest:
    """Represents a tool execution request made by an agent."""
    tool_name: str
    arguments: Dict[str, Any]

@dataclass
class AgentContext:
    """Shared state passed during multi-agent handoffs."""
    user_info: Dict[str, Any] = field(default_factory=dict)
    group_info: Dict[str, Any] = field(default_factory=dict)
    sender_member_info: Dict[str, Any] = field(default_factory=dict)
    biz_info: Dict[str, Any] = field(default_factory=dict)
    user_biz_info: Dict[str, Any] = field(default_factory=dict)
    evidence_ids: str = "none"
    iterations: int = 0

@dataclass
class RoutingDecision:
    """Final structured routing decision matching evaluation contract."""
    message_id: str
    action: ActionType
    message_type: MessageType
    reason: str
    confidence: float
    evidence_message_ids: str

    def to_dict(self) -> Dict[str, Any]:
        """Converts decision object to a dictionary."""
        return {
            "message_id": self.message_id,
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": round(float(self.confidence), 2),
            "evidence_message_ids": self.evidence_message_ids
        }
