# Spam & Forward Detection Agent
from .base_agent import BaseAgent

GREETING_KEYWORDS = [
    "good morning", "good evening", "good night", "stay blessed", "blessing",
    "bhagwan", "sabka bhala", "sabko", "blessed day", "smile today",
    "share this blessing", "share with someone who needs", "stay positive",
    "peace be upon", "salaam",
]

FORWARD_KEYWORDS = [
    "fwd", "forward", "forwarded", "as received", "share kar dena",
    "share in all groups", "send this to", "share with everyone",
    "do not break the chain", "don't break the chain", "share this to ten",
    "for good luck", "chain",
]

HEALTH_HOAX_KEYWORDS = [
    "stop all tablets", "herbal mix", "ancient remedy", "health secret",
    "doctors don't usually tell", "avoid all tablets", "drink warm water",
    "one habit will fix health", "send this to all family",
]

# Informational content that is often forwarded but is read, not muted
INFO_FORWARD_EXCEPTION = [
    "market note", "no intraday call", "intraday", "chart", "weekly",
    "opened higher", "earnings commentary", "sector",
]

# Unsolicited outreach from low-trust unverified businesses (pitches, callbacks)
UNVERIFIED_OUTREACH = [
    "admission counselor", "arrange a call back", "callback", "call back",
    "investment", "loan", "scheme", "enrolment", "enrollment", "interested to know more",
    "exclusive invite", "express interest", "quick session",
]


class SpamForwardAgent(BaseAgent):
    def __init__(self, context_db):
        super().__init__(context_db)

    def process(self, msg, context):
        msg_text = str(msg.get("message_text") or "")
        text_lower = msg_text.lower()
        conv_type = msg.get("conversation_type")
        forwarded_count = float(msg.get("forwarded_count") or 0)
        user_group_muted = int(context.get("user_group_muted") or 0)

        is_chain = forwarded_count >= 3
        is_greeting = any(k in text_lower for k in GREETING_KEYWORDS)
        is_forward_text = any(k in text_lower for k in FORWARD_KEYWORDS)
        is_health_hoax = any(k in text_lower for k in HEALTH_HOAX_KEYWORDS)
        is_info_forward = any(k in text_lower for k in INFO_FORWARD_EXCEPTION)

        # Informational market/finance forwards are read, not muted
        if is_info_forward and is_chain:
            return None

        if conv_type == "group" and is_chain:
            # Pure blessing/greeting chains
            if is_greeting and (is_forward_text or is_chain):
                return {
                    "action": "mute",
                    "message_type": "greeting",
                    "reason": f"Forwarded blessing/greeting chain (forwarded {int(forwarded_count)} times) in a group the user mostly ignores.",
                    "confidence": 0.9,
                    "agent_name": "SpamForwardAgent",
                }
            # Health misinformation chains
            if is_health_hoax:
                return {
                    "action": "mute",
                    "message_type": "forward",
                    "reason": f"Forwarded health-misinformation chain (forwarded {int(forwarded_count)} times) with unverified medical advice.",
                    "confidence": 0.9,
                    "agent_name": "SpamForwardAgent",
                }
            # Generic chain forwards (only when the text itself is forward-marked)
            if is_forward_text:
                return {
                    "action": "mute",
                    "message_type": "forward",
                    "reason": f"Repeated forward chain (forwarded {int(forwarded_count)} times) that the user consistently ignores.",
                    "confidence": 0.87,
                    "agent_name": "SpamForwardAgent",
                }

        if conv_type == "personal" and is_chain and is_health_hoax:
            return {
                "action": "mute",
                "message_type": "forward",
                "reason": f"Forwarded health-misinformation chain (forwarded {int(forwarded_count)} times) with unverified medical advice.",
                "confidence": 0.88,
                "agent_name": "SpamForwardAgent",
            }

        # Unsolicited outreach from an unverified, heavily-reported business account
        if conv_type == "business":
            biz_info = context.get("biz_info", {})
            is_verified = bool(biz_info.get("verified") == 1) if biz_info else False
            if not is_verified and biz_info:
                reports = float(biz_info.get("user_reports_30d") or 0)
                if reports >= 10:
                    content = (msg_text + " " + str(context.get("media_text") or "")).lower()
                    if any(k in content for k in UNVERIFIED_OUTREACH):
                        return {
                            "action": "mute",
                            "message_type": "spam",
                            "reason": f"Unsolicited outreach from '{biz_info.get('display_name')}', an unverified sender with {int(reports)} recent user reports.",
                            "confidence": 0.88,
                            "agent_name": "SpamForwardAgent",
                        }

        return None
