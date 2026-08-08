"""
Tool Registry & Function Definitions
Exposes structured tools used by specialized agents in the agent orchestration loop.
"""
from typing import Dict, Any, Callable, List, Optional
from schema import AgentContext

class ToolRegistry:
    """Registry managing available tools and their function signatures."""

    def __init__(self, context_db: Dict[str, Any]):
        self.context_db = context_db
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._register_default_tools()

    def register_tool(self, name: str, description: str, func: Callable):
        """Registers a function as an executable tool."""
        self._tools[name] = {
            "name": name,
            "description": description,
            "func": func
        }

    def execute_tool(self, tool_name: str, **kwargs) -> Any:
        """Executes a tool by name with arguments."""
        if tool_name not in self._tools:
            raise ValueError(f"Tool '{tool_name}' is not registered.")
        return self._tools[tool_name]["func"](**kwargs)

    def list_tools(self) -> List[Dict[str, str]]:
        """Returns descriptions of all registered tools."""
        return [{"name": v["name"], "description": v["description"]} for v in self._tools.values()]

    def _register_default_tools(self):
        """Registers system tools for agent invocation."""
        
        def check_business_verification(business_id: str) -> Dict[str, Any]:
            """Checks if a business account is verified and fetches domain metadata."""
            biz_map = self.context_db.get("business_map", {})
            return biz_map.get(business_id, {"verified": 0, "official_domain": "unknown"})

        def check_user_opt_out_history(user_id: str, business_id: str) -> Dict[str, Any]:
            """Retrieves user opt-out and dismissal history for a given business."""
            user_biz_map = self.context_db.get("user_biz_map", {})
            return user_biz_map.get((user_id, business_id), {"allows_promotions": 0, "messages_dismissed_30d": 0})

        def check_group_role(group_id: str, user_id: str) -> Dict[str, Any]:
            """Checks user role (admin/member) in a group chat."""
            group_members_map = self.context_db.get("group_members_map", {})
            return group_members_map.get((group_id, user_id), {"role": "member"})

        self.register_tool(
            "check_business_verification",
            "Checks if a business account is verified and fetches domain metadata.",
            check_business_verification
        )
        self.register_tool(
            "check_user_opt_out_history",
            "Retrieves user opt-out and dismissal history for a given business.",
            check_user_opt_out_history
        )
        self.register_tool(
            "check_group_role",
            "Checks user role (admin/member) in a group chat.",
            check_group_role
        )
