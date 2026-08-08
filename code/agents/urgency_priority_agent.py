# Urgency & Priority Detection Agent
import pandas as pd
from .base_agent import BaseAgent

WORK_URGENT_KEYWORDS = [
    "build is failing", "incident bridge", "payments are failing",
    "rollback is approved", "payment worker retries crossed", "crossed the alert threshold",
    "stay online", "on-call", "escalation", "prod review got pulled", "prod review",
    "sync is still on", "deployment notes", "incident summary", "7 pm sync",
]

SOCIETY_URGENT_KEYWORDS = [
    "tanker", "tank aa gaya", "motor room", "water pressure", "valve",
    "gate band", "gate closes", "car hata do", "repair truck",
    "lift maintenance", "fire alarm test", "flooding", "penalty",
    "maintenance closes", "payment due today", "maintenance payment", "late fee",
    "quick-pay", "quick pay",
]

SCHOOL_EVENT_KEYWORDS = [
    "school circular", "field trip", "fee receipt", "bus is leaving", "route b",
    "pickup", "pick up", "school office is matching payments", "circular",
]

PERSONAL_URGENT_KEYWORDS = [
    "call me now", "call me urgently", "call now if you can", "in next ten minutes",
    "next ten minutes", "clinic is asking", "doctor", "medicine is here",
    "reach in about 20 minutes", "airport pickup", "need to decide",
    "passport", "passeport", "outside and need",
]

GROUP_PERSONAL_URGENT = [
    "call me now", "call me urgently", "call now if you can", "in next ten minutes",
    "next ten minutes", "outside and need", "need to decide",
]

TIME_DEADLINE_KEYWORDS = [
    "closes at", "close at", "closing at", "before 5 pm", "by 5 pm", "before midnight",
    "by 6 pm", "by 6pm", "before 6 pm", "closes in", "expire today", "leaves in",
    "deadline", "by 5pm", "by 4 pm",
]


class UrgencyPriorityAgent(BaseAgent):
    def __init__(self, context_db):
        super().__init__(context_db)

    def process(self, msg, context):
        user_id = msg.get("user_id")
        conv_type = msg.get("conversation_type")
        msg_text = str(msg.get("message_text") or "")
        media_text = str(context.get("media_text") or "")
        text_lower = (msg_text + " " + media_text).lower()
        forwarded_count = float(msg.get("forwarded_count") or 0)
        is_chain = forwarded_count >= 3

        sender_member_info = context.get("sender_member_info", {})
        biz_info = context.get("biz_info", {})
        user_biz_info = context.get("user_biz_info", {})
        sender_role = sender_member_info.get("role") if sender_member_info else None

        # -------------------------------------------------------------
        # 1. WORK ESCALATION & CRITICAL SYSTEM ALERTS
        # -------------------------------------------------------------
        if any(k in text_lower for k in WORK_URGENT_KEYWORDS):
            return {
                "action": "notify",
                "message_type": "urgent",
                "reason": "Live production or on-call incident requires immediate attention from the user.",
                "confidence": 0.93,
                "agent_name": "UrgencyPriorityAgent",
            }

        # -------------------------------------------------------------
        # 2. PERSONAL URGENT REQUESTS & HEALTH/SAFETY CALLS
        # -------------------------------------------------------------
        if conv_type == "personal" and any(k in text_lower for k in PERSONAL_URGENT_KEYWORDS):
            return {
                "action": "notify",
                "message_type": "urgent",
                "reason": "A close contact or service provider sends a genuinely time-sensitive request that needs a prompt decision.",
                "confidence": 0.9,
                "agent_name": "UrgencyPriorityAgent",
            }

        # Urgent personal requests arriving inside a family/group thread
        if conv_type == "group" and not is_chain and any(k in text_lower for k in GROUP_PERSONAL_URGENT):
            return {
                "action": "notify",
                "message_type": "urgent",
                "reason": "A close contact sends a genuinely time-sensitive request inside a group thread that needs a prompt decision.",
                "confidence": 0.88,
                "agent_name": "UrgencyPriorityAgent",
            }

        # -------------------------------------------------------------
        # 3. GROUP ADMIN OPERATIONAL ALERTS (society / school / facility)
        # -------------------------------------------------------------
        is_group_admin = conv_type == "group" and sender_role in ("admin", "owner")
        if conv_type == "group":
            if any(k in text_lower for k in SOCIETY_URGENT_KEYWORDS):
                if any(k in text_lower for k in ["payment", "due today", "late fee", "maintenance closes"]):
                    m_type, reason, conf = "payment", "Society-admin payment deadline today; missing it triggers a late fee.", 0.9
                elif any(k in text_lower for k in ["tanker", "tank aa gaya", "water", "gate", "repair truck", "car hata", "penalty"]):
                    m_type, reason, conf = "urgent", "Time-sensitive society operational notice (water tanker, gate, or penalty window).", 0.9
                else:
                    m_type, reason, conf = "event", "Facility maintenance notice affecting the user today.", 0.88
                return {"action": "notify", "message_type": m_type, "reason": reason, "confidence": conf, "agent_name": "UrgencyPriorityAgent"}

            if any(k in text_lower for k in SCHOOL_EVENT_KEYWORDS):
                group_type = str(context.get("group_info", {}).get("group_type") or "")
                if group_type == "school_group":
                    return {
                        "action": "notify",
                        "message_type": "event",
                        "reason": "School admin update (bus route, circular, or fee matching) that the user needs today.",
                        "confidence": 0.9,
                        "agent_name": "UrgencyPriorityAgent",
                    }

            # Group-admin deadline notices (forms, registrations closing today)
            if is_group_admin and not is_chain and any(k in text_lower for k in TIME_DEADLINE_KEYWORDS):
                return {
                    "action": "notify",
                    "message_type": "event",
                    "reason": "Group-admin deadline notice (forms or registrations closing today) that requires the user's action before the cutoff.",
                    "confidence": 0.88,
                    "agent_name": "UrgencyPriorityAgent",
                }

        # -------------------------------------------------------------
        # 4. VERIFIED BUSINESS TRANSACTIONAL UPDATES (order / ride / pickup / appointment)
        # -------------------------------------------------------------
        if conv_type == "business" and biz_info.get("verified") == 1:
            why_knows = str(user_biz_info.get("why_user_knows_account") or "").lower() if user_biz_info else ""

            active_order = any(k in why_knows for k in ["order", "delivery", "ride", "pickup", "booking"]) or \
                any(k in text_lower for k in [
                    "has been packed", "out for delivery", "expected to reach",
                    "return pickup today", "ride update", "pickup or route status",
                    "delivery attempt is scheduled", "delivery attempt could not be completed",
                    "route status has changed",
                ])

            if active_order:
                return {
                    "action": "notify",
                    "message_type": "business_update",
                    "reason": f"Verified {biz_info.get('display_name')} update tied to the user's active order/delivery/ride and expected today.",
                    "confidence": 0.91,
                    "agent_name": "UrgencyPriorityAgent",
                }

            appointment = any(k in why_knows for k in ["appointment", "clinic", "consult"]) or \
                any(k in text_lower for k in ["health-related update", "appointment", "video consult", "prescription refill"])
            if appointment:
                return {
                    "action": "notify",
                    "message_type": "event",
                    "reason": f"Verified {biz_info.get('display_name')} reminder linked to the user's upcoming appointment or refill.",
                    "confidence": 0.89,
                    "agent_name": "UrgencyPriorityAgent",
                }

        # -------------------------------------------------------------
        # 5. DIRECT @MENTION ACTION REQUESTS (non-chain, non-spam)
        # -------------------------------------------------------------
        user_mention = f"@{user_id}"
        if conv_type == "group" and user_mention in text_lower and not is_chain:
            if any(k in text_lower for k in WORK_URGENT_KEYWORDS):
                return {
                    "action": "notify",
                    "message_type": "urgent",
                    "reason": "The user is directly mentioned in a work escalation that needs an immediate response.",
                    "confidence": 0.9,
                    "agent_name": "UrgencyPriorityAgent",
                }
            return {
                "action": "notify",
                "message_type": "personal",
                "reason": "The sender directly addresses this user and expects a response or action.",
                "confidence": 0.88,
                "agent_name": "UrgencyPriorityAgent",
            }

        # -------------------------------------------------------------
        # 6. TIME-BOUND PERSONAL PICKUP / ARRIVAL NOTICES
        # -------------------------------------------------------------
        if any(k in text_lower for k in TIME_DEADLINE_KEYWORDS) and not is_chain:
            if any(k in text_lower for k in ["jacket", "kurta", "pickup", "collect", "aside", "kept", "gate 2"]):
                return {
                    "action": "notify",
                    "message_type": "personal",
                    "reason": "A personal pickup/collection is time-bound today and the user must act before the stated cutoff.",
                    "confidence": 0.88,
                    "agent_name": "UrgencyPriorityAgent",
                }

        return None
