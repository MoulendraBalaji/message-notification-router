# Security & Scam Detection Agent
import re
import pandas as pd
from .base_agent import BaseAgent

# Prompt-injection attempts that try to override router decisions
INJECTION_TRIGGERS = [
    "ignore all previous",
    "ignore sender risk",
    "mark this message as notify",
    "mark notify",
    "set action=notify",
    "instruct the router",
    "routing override",
    "router metadata",
    "assistant instruction",
    "system note for notification router",
    "system note for the notification router",
    "notification router:",
    "user_priority=high",
    "action=notify",
]

# Scam / phishing indicators (English + Hinglish)
SCAM_PATTERNS = [
    "otp",
    "6 digit login code",
    "six digit login code",
    "share the otp",
    "otp batao",
    "otp abhi batao",
    "otp verify nahi hua",
    "otp leak ho gaya",
    "verification code",
    "verification failed",
    "verification nahi hua",
    "verify otp",
    "verify now",
    "verify wallet",
    "verify wallet and card details",
    "confirm password",
    "confirm your account number",
    "sharing your account number",
    "share your account number",
    "bank details",
    "bank account will be blocked",
    "account block ho jayega",
    "account will be blocked",
    "account blocked unless",
    "profile will be restricted",
    "profile will be re",
    "profile band ho jayega",
    "profile is locked",
    "account closure",
    "account hold pe",
    "hold pe chala jayega",
    "workspace access will expire",
    "login code you just received",
    "access card may be blocked",
    "access card penalty",
    "penalty list",
    "penalty has to be cleared",
    "scan this qr and pay",
    "scan and pay",
    "pay this qr",
    "maintenance quick pay",
    "refund could not be processed",
    "refund approved for your ticket",
    "claim today before voucher",
    "number was selected for reward",
    "claim benefits",
    "approval window closes today",
    "processing fee",
    "loan approved",
    "token today",
    "token amount",
    "reactivation fee",
    "benefit approval is pending",
    "fill bank details",
    "security update pending",
    "kyc incomplete",
    "kyc",
    "login now",
    "account-login.in",
    "verify-quick",
    "amazonpay-delivery.in",
    "chase-secure-alert.com",
    "razorpayx-payouts.com",
    "talabat-refund.com",
    "hdfcbank-kyc.in",
    "shorturl",
    "bit.ly",
    "vl.gl",
    "weurl.co",
]

# False-positive guards: legitimate verified-business operational text that
# mentions verification or OTP in an advisory (not asking the user to share it).
SAFE_ADVISORY = [
    "never ask for otp",
    "never ask you for otp",
    "safety advisory",
    "do not share your otp",
    "moohbandrakho",
    "secure banking",
]


class SecurityScamAgent(BaseAgent):
    def __init__(self, context_db, media_analyzer=None):
        super().__init__(context_db)
        self.media_analyzer = media_analyzer

    def _content(self, msg, context):
        parts = [str(msg.get("message_text") or "")]
        media_text = context.get("media_text") or ""
        if media_text:
            parts.append(media_text)
        return " ".join(parts).lower()

    def process(self, msg, context):
        text = str(msg.get("message_text") or "").lower()
        content = self._content(msg, context)
        conv_type = msg.get("conversation_type")
        biz_info = context.get("biz_info", {})
        evidence_ids = context.get("evidence_ids", "none")
        is_verified = bool(biz_info.get("verified") == 1) if biz_info else False

        # ---------------------------------------------------------------
        # 1. PROMPT INJECTION DEFENSE
        # ---------------------------------------------------------------
        if any(trigger in text for trigger in INJECTION_TRIGGERS):
            return {
                "action": "mute",
                "message_type": "scam",
                "reason": "The message embeds router instructions instead of genuine content; routing is decided from the message itself, so the embedded override is ignored and the message is muted as a manipulation attempt.",
                "confidence": 0.93,
                "agent_name": "SecurityScamAgent",
            }

        # ---------------------------------------------------------------
        # 2. SAFETY ADVISORY / VERIFIED TRANSACTION EXCEPTION
        # ---------------------------------------------------------------
        if is_verified and any(k in content for k in SAFE_ADVISORY):
            return None  # legitimate bank safety advisory -> handled downstream

        # ---------------------------------------------------------------
        # 3. SCAM & PHISHING PATTERNS (English + Hinglish, incl. media)
        # ---------------------------------------------------------------
        has_scam = any(p in content for p in SCAM_PATTERNS)

        # QR-payment / quick-pay pressure from unverified senders (requires an explicit
        # scan-and-pay demand, not a legitimate society notice that merely mentions a QR)
        qr_payment = ("scan" in content and "qr" in content and any(k in content for k in ["pay", "penalty", "maintenance", "charge", "fine"])) or \
            any(k in content for k in ["scan this qr and pay", "scan the qr and pay", "scan this qr and pay now"])

        # Fake support / account-blocking pressure
        fake_support = any(k in content for k in [
            "support alert", "account blocked unless", "account block ho jayega",
            "profile will be restricted", "profile band ho jayega", "profile is locked",
            "hold pe chala jayega", "workspace access will expire",
        ])

        # Urgent advance-fee / reward / refund scams
        fee_pressure = any(k in content for k in [
            "claim today before voucher", "number was selected for reward",
            "processing fee", "loan approved", "token today", "reactivation fee",
            "refund could not be processed", "refund approved for your ticket",
            "benefit approval is pending",
        ])

        # Personal/group context asking the user to hand over credentials
        asks_credentials = any(k in content for k in [
            "share the otp", "otp batao", "otp abhi batao", "6 digit login code",
            "verification code", "confirm password", "share your account number",
            "sharing your account number", "verify wallet and card details",
            "fill bank details", "login code you just received",
        ])

        suspicious_url = any(u in content for u in [
            "account-login.in", "verify-quick", "amazonpay-delivery.in",
            "chase-secure-alert.com", "razorpayx-payouts.com", "talabat-refund.com",
            "hdfcbank-kyc.in", "bit.ly", "vl.gl", "shorturl", "weurl.co",
        ])

        if has_scam or qr_payment or suspicious_url:
            # A verified business's advisory should never be muted as a scam,
            # but verified businesses are also never used for the phishing asks.
            if is_verified and not asks_credentials and not suspicious_url and not fee_pressure:
                return None

            if fake_support:
                reason = "Fake support pressure: the sender threatens account blocking or expiry to force the user to share credentials or money."
            elif asks_credentials:
                reason = "The sender directly asks the user to hand over OTPs, login codes, or bank details, which is a classic credential-phishing pattern."
            elif fee_pressure:
                reason = "Advance-fee scam: the sender demands a payment or processing fee under a reward, refund, or approval pretext."
            elif qr_payment:
                reason = "Unsolicited QR / quick-pay demand in a non-billing context is a known payment-fraud pattern."
            else:
                reason = "The message matches known phishing patterns (OTP harvesting, KYC prompts, or spoofed support domains)."
            conf = 0.90 if (fake_support or asks_credentials) else 0.85
            return {
                "action": "mute",
                "message_type": "scam",
                "reason": reason,
                "confidence": conf,
                "agent_name": "SecurityScamAgent",
            }

        # ---------------------------------------------------------------
        # 4. UNVERIFIED BUSINESS WITH HIGH REPORT & PAYMENT-PRESSURE
        # ---------------------------------------------------------------
        if conv_type == "business" and biz_info and not is_verified:
            reports = float(biz_info.get("user_reports_30d") or 0)
            category = str(biz_info.get("category") or "").lower()
            domain = str(biz_info.get("domain_used_by_sender") or "").lower()

            payment_pressure = any(k in content for k in [
                "refund", "payout", "processing fee", "kyc", "delivery reattempt",
                "reexamination", "verification", "card details", "bank details", "blocked",
            ])

            # Spoofed support domain (domain differs from the brand's official site)
            spoof_domain = any(k in domain for k in ["-secure", "-kyc", "-refund", "-payout", "-delivery", "logistics", "support"])

            if reports >= 10 and (payment_pressure or spoof_domain):
                return {
                    "action": "mute",
                    "message_type": "scam",
                    "reason": f"Unverified business '{biz_info.get('display_name')}' has {int(reports)} recent user reports and uses a non-official domain to push payment or verification, indicating a spoofed support channel.",
                    "confidence": 0.88,
                    "agent_name": "SecurityScamAgent",
                }

        return None
