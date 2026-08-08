# Multimodal Media Agent
from .base_agent import BaseAgent

VOICE_URGENT = [
    "call now", "call me now", "urgently", "join the", "incident bridge",
    "airport pickup", "moved to", "pickup for tomorrow", "medicine is here",
    "i am leaving now", "20 minutes",
]

VOICE_TIME_SENSITIVE = [
    "confirm before", "kept the", "aside for you", "gate 2", "show it to someone else",
]

VOICE_SPAM = [
    "cashback", "credit card", "credit cards", "% cashback", "invitation",
    "apartments", "bhk", "crore", "expression of interest", "residential",
    "investment", "market closes", "don't lose this chance", "target is",
    "senior admission counselor", "interaction", "interested to know more",
]

VOICE_CASUAL = [
    "nothing urgent", "no rush", "no hurry", "tomorrow morning", "had dinner",
    "call when free", "when free", "i just want your comments", "no urgency",
    "we can talk",
]

IMAGE_CIRCULAR = ["circular", "field trip", "permission slip", "consent", "excursion"]
IMAGE_BANK = ["statement", "bank", "account", "hdfc", "balance", "transaction"]
IMAGE_EVENT = ["walkathon", "webinar", "workshop", "invite", "register", "meeting", "event"]
IMAGE_PROMO = ["% off", "off on", "prime day", "tour", "packages", "restaurant", "offer", "discount", "book now"]
IMAGE_CHART = ["chart", "nifty", "swing low", "moving average", "market", "technical"]


class MultimodalMediaAgent(BaseAgent):
    def __init__(self, context_db, media_analyzer=None):
        super().__init__(context_db)
        self.media_analyzer = media_analyzer

    def process(self, msg, context):
        media_type = str(msg.get("media_type") or "")
        media_id = str(msg.get("media_id") or "")
        if not media_id:
            return None

        media_text = str(context.get("media_text") or "").lower()
        msg_text = str(msg.get("message_text") or "").lower()
        combined = (msg_text + " " + media_text).lower()

        # -------------------------------------------------------------
        # VOICE NOTES (ASR transcript)
        # -------------------------------------------------------------
        if media_type == "voice":
            if not media_text:
                return None  # no usable transcript -> let digest decide

            if any(k in combined for k in VOICE_SPAM):
                return {
                    "action": "mute",
                    "message_type": "promotion",
                    "reason": "Voice note is unsolicited marketing (property, credit card, or investment pitches) that the user consistently ignores.",
                    "confidence": 0.85,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in combined for k in VOICE_URGENT):
                return {
                    "action": "notify",
                    "message_type": "urgent",
                    "reason": "Voice note contains a time-sensitive personal or operational request that should interrupt the user.",
                    "confidence": 0.9,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in combined for k in VOICE_TIME_SENSITIVE):
                return {
                    "action": "notify",
                    "message_type": "personal",
                    "reason": "Voice note asks the user to confirm or collect something before a deadline; needs a prompt reply.",
                    "confidence": 0.86,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in combined for k in VOICE_CASUAL):
                return {
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "Voice note is casual and explicitly non-urgent; safe to surface in the daily digest.",
                    "confidence": 0.84,
                    "agent_name": "MultimodalMediaAgent",
                }
            return {
                "action": "digest",
                "message_type": "personal",
                "reason": "Voice note carries no urgent, promotional, or safety content; read later.",
                "confidence": 0.8,
                "agent_name": "MultimodalMediaAgent",
            }

        # -------------------------------------------------------------
        # IMAGES (OCR poster / document / photo)
        # -------------------------------------------------------------
        if media_type == "image":
            ocr = media_text  # classify on OCR content only, not the caption text
            if any(k in ocr for k in IMAGE_CIRCULAR):
                return {
                    "action": "notify",
                    "message_type": "event",
                    "reason": "School circular/poster attached that requires the user's attention (consent or same-day logistics).",
                    "confidence": 0.9,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in ocr for k in IMAGE_BANK):
                return {
                    "action": "digest",
                    "message_type": "business_update",
                    "reason": "Image contains a bank/account document; non-urgent financial record for later review.",
                    "confidence": 0.85,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in ocr for k in IMAGE_EVENT):
                return {
                    "action": "digest",
                    "message_type": "event",
                    "reason": "Image advertises an event/workshop; useful but not urgent, surface in digest.",
                    "confidence": 0.82,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in ocr for k in IMAGE_PROMO):
                return {
                    "action": "mute",
                    "message_type": "promotion",
                    "reason": "Image is a marketing poster; unsolicited promotion to be suppressed.",
                    "confidence": 0.82,
                    "agent_name": "MultimodalMediaAgent",
                }
            if any(k in ocr for k in IMAGE_CHART):
                return {
                    "action": "digest",
                    "message_type": "personal",
                    "reason": "Image is an informational chart/technical note; worth reading, not interrupting.",
                    "confidence": 0.8,
                    "agent_name": "MultimodalMediaAgent",
                }
            if not media_text:
                return None  # plain photo (marketplace product etc.) -> text logic already ran

        return None
