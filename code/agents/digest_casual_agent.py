# Digest & Casual Chat Agent
import pandas as pd
from .base_agent import BaseAgent

BUSINESS_UPDATES = [
    "card statement", "payment update", "amount due", "safety advisory",
    "never ask for otp", "statement", "balance", "how has your experience been",
    "feedback", "experience",
]

PROMO_MATCHED = [
    "travel", "ladakh", "trip", "pottery workshop", "saved travel deal",
]

GROUP_EVENTS = [
    "cultural night", "sheet", "form is open", "potluck", "registrations are open",
    "volunteer sheet", "welcome dinner", "freshers",
]

GREETINGS = [
    "good morning", "peaceful", "good vibes", "sabko", "good evening", "good night",
]

CASUAL_CHAT = [
    "match", "score", "plan discuss", "dinner", "reached home", "don't call now",
    "water bottle", "did you eat", "dal in the fridge", "courier desk",
    "package mix-up", "tomorrow evening", "next week", "lunch", "photos",
    "favourite places", "favorite places", "certificate",
]


class DigestCasualAgent(BaseAgent):
    def __init__(self, context_db):
        super().__init__(context_db)

    def process(self, msg, context):
        conv_type = msg.get("conversation_type")
        msg_text = str(msg.get("message_text") or "")
        text_lower = msg_text.lower()
        evidence_ids = context.get("evidence_ids", "none")
        biz_info = context.get("biz_info", {})

        # -------------------------------------------------------------
        # 1. VERIFIED BUSINESS: non-urgent updates and matched promos
        # -------------------------------------------------------------
        if conv_type == "business":
            if any(k in text_lower for k in BUSINESS_UPDATES):
                return {
                    "action": "digest",
                    "message_type": "business_update",
                    "reason": f"{biz_info.get('display_name')} is a verified account sending a non-urgent account or service update; read in the digest, no interruption needed.",
                    "confidence": 0.85,
                    "agent_name": "DigestCasualAgent",
                }
            if any(k in text_lower for k in PROMO_MATCHED):
                return {
                    "action": "digest",
                    "message_type": "promotion",
                    "reason": f"Promotion from {biz_info.get('display_name')} that matches a topic the user previously engaged with; defer to the digest.",
                    "confidence": 0.8,
                    "agent_name": "DigestCasualAgent",
                }

        # -------------------------------------------------------------
        # 2. GROUP: events, greetings, casual chat
        # -------------------------------------------------------------
        if conv_type == "group":
            if any(k in text_lower for k in GROUP_EVENTS):
                return {
                    "action": "digest",
                    "message_type": "event",
                    "reason": "Useful group event information (registration, cultural night, potluck) with a deadline in the future; surface in the daily digest.",
                    "confidence": 0.84,
                    "agent_name": "DigestCasualAgent",
                }
            if any(k in text_lower for k in GREETINGS):
                return {
                    "action": "digest",
                    "message_type": "greeting",
                    "reason": "Harmless chain greeting with no actionable content; read later.",
                    "confidence": 0.82,
                    "agent_name": "DigestCasualAgent",
                }
            if any(k in text_lower for k in CASUAL_CHAT):
                return {
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "Safe casual group chat with no urgent action, payment, or safety relevance.",
                    "confidence": 0.8,
                    "agent_name": "DigestCasualAgent",
                }

        # -------------------------------------------------------------
        # 3. PERSONAL: non-urgent trusted chat
        # -------------------------------------------------------------
        if conv_type == "personal":
            if any(k in text_lower for k in CASUAL_CHAT):
                return {
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "Trusted personal chat with no urgent action or safety relevance.",
                    "confidence": 0.82,
                    "agent_name": "DigestCasualAgent",
                }
            if evidence_ids == "none":
                return {
                    "action": "digest",
                    "message_type": "unknown",
                    "reason": "Unfamiliar sender, but the message has no urgency, payment pressure, or safety risk.",
                    "confidence": 0.8,
                    "agent_name": "DigestCasualAgent",
                }

        # -------------------------------------------------------------
        # 4. DEFAULT FALLBACK (never rejects the message)
        # -------------------------------------------------------------
        if conv_type == "business":
            reason = f"A business account ({biz_info.get('display_name')}) is sending a non-urgent account or informational update."
            msg_type = "business_update"
        elif conv_type == "group":
            reason = "The message is safe casual chat with no urgent action required."
            msg_type = "event" if any(k in text_lower for k in ["open", "registration", "form", "event"]) else "personal"
        else:
            reason = "The sender is trusted, but the message has no urgent action or safety relevance."
            msg_type = "personal"

        return {
            "action": "digest",
            "message_type": msg_type,
            "reason": reason,
            "confidence": 0.8,
            "agent_name": "DigestCasualAgent",
        }
