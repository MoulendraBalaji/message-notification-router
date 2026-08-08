"""
Base Agent Abstract Interface
Defines standard agent properties, execution interface, and tool binding.
"""
from typing import Dict, Any, Optional
from schema import AgentContext

class BaseAgent:
    """Base interface for all domain-specific intelligent sub-agents."""

    def __init__(self, context_db: Dict[str, Any]):
        self.context_db = context_db

    def process(self, msg: Dict[str, Any], context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Processes an incoming message dictionary and returns a decision dict or None.
        
        Args:
            msg (Dict[str, Any]): Incoming message attributes.
            context (Dict[str, Any]): Shared execution context.
            
        Returns:
            Optional[Dict[str, Any]]: Routing opinion dictionary if handled, else None.
        """
        raise NotImplementedError("Subclasses must implement process method.")
