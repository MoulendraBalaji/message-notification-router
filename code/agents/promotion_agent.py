# Business Promotion & Opt-out Agent
import pandas as pd
from .base_agent import BaseAgent

PROMO_KEYWORDS = [
    "50% off", "40% off", "30% off", "20% off", "10% off", "% cashback",
    "welcome offer", "first order", "shopping offer", "shopping benefit",
    "you just dropped something", "limited shopping benefit", "selected products",
    "coupon", "sale", "discount", "offer available", "exclusive", "membership",
    "saved travel deal", "travel deal", "tour packages", "book now", "itinerary",
    "up to 60%", "up to 40%", "reward", "offer", "promo", "voucher",
    "benefit is available", "offer is available", "claim offer", "grab",
    "deal is available", "price", "cashback", "block 1200 sq ft", "plots",
]

RESALE_KEYWORDS = [
    "selling", "kurta", "denim jacket", "jacket aside", "recliner", "barely used",
    "worn once", "warehouse pickup", "as new", "resale", "keep it till", "buyer",
    "cash or upi", "property", "apartments", "1, 2, 3 and 4 bhk", "plot",
]

# Business messages that look like account/service info, not marketing
NOT_PROMO_KEYWORDS = [
    "card statement", "payment update", "amount due", "has been packed",
    "delivery", "refund", "appointment", "health-related update", "feedback",
    "how has your experience been", "safety advisory", "ride update", "pickup",
    "order ending", "invoice", "receipt", "statement",
]


class PromotionAgent(BaseAgent):
    def __init__(self, context_db):
        super().__init__(context_db)

    def process(self, msg, context):
        conv_type = msg.get("conversation_type")
        msg_text = str(msg.get("message_text") or "")
        text_lower = msg_text.lower()
        biz_info = context.get("biz_info", {})
        user_biz_info = context.get("user_biz_info", {})
        forwarded_count = float(msg.get("forwarded_count") or 0)

        is_promo = any(k in text_lower for k in PROMO_KEYWORDS)
        is_resale = any(k in text_lower for k in RESALE_KEYWORDS)
        is_not_promo = any(k in text_lower for k in NOT_PROMO_KEYWORDS)

        # -------------------------------------------------------------
        # 1. BUSINESS MARKETING MESSAGES
        # -------------------------------------------------------------
        if conv_type == "business":
            if is_promo and not is_not_promo:
                allows = int(user_biz_info.get("allows_promotions") or 0) if user_biz_info else 0
                opted_out = bool(user_biz_info and pd.notna(user_biz_info.get("promotions_opted_out_at")))
                dismissed = float(user_biz_info.get("messages_dismissed_30d") or 0) if user_biz_info else 0
                user_dismiss = float(context.get("user_info", {}).get("notifications_dismissed_30d") or 0)

                if allows == 1 and not opted_out:
                    return {
                        "action": "digest",
                        "message_type": "promotion",
                        "reason": f"Promotional message from {biz_info.get('display_name')} for a topic the user has opted into; surfaced in the daily digest instead of interrupting.",
                        "confidence": 0.83,
                        "agent_name": "PromotionAgent",
                    }
                if opted_out or allows == 0 or dismissed >= 3 or user_dismiss >= 50:
                    return {
                        "action": "mute",
                        "message_type": "promotion",
                        "reason": f"{biz_info.get('display_name')} marketing is muted because the user opted out of or repeatedly dismisses similar offers.",
                        "confidence": 0.85,
                        "agent_name": "PromotionAgent",
                    }
                return {
                    "action": "mute",
                    "message_type": "promotion",
                    "reason": f"Unsolicited marketing from {biz_info.get('display_name')} with no evidence of user interest.",
                    "confidence": 0.8,
                    "agent_name": "PromotionAgent",
                }

        # -------------------------------------------------------------
        # 2. GROUP RESALE / CLASSIFIEDS MARKETING
        # -------------------------------------------------------------
        if conv_type == "group" and (is_resale or is_promo):
            user_dismiss = float(context.get("user_info", {}).get("notifications_dismissed_30d") or 0)
            if user_dismiss >= 50 or forwarded_count >= 3:
                return {
                    "action": "mute",
                    "message_type": "promotion",
                    "reason": "Classifieds / resale marketing in a group thread; this user repeatedly dismisses such offers and similar chains are ignored.",
                    "confidence": 0.86,
                    "agent_name": "PromotionAgent",
                }
            return {
                "action": "digest",
                "message_type": "promotion",
                "reason": "Classifieds / resale listing in a group thread that this user still opens; surfaced in the daily digest instead of interrupting.",
                "confidence": 0.8,
                "agent_name": "PromotionAgent",
            }

        return None
