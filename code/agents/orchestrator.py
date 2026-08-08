"""
Master Consensus Orchestrator Agent
-----------------------------------
Coordinates specialized sub-agents in priority order:
  security & scam  -> urgency / verified business -> forward & greeting
  -> promotion -> multimodal media -> digest fallback

Each sub-agent emits a structured routing opinion. The first opinion that
confidently classifies the message is returned (highest-risk signals win).
Guardrails validate schema, cap iterations, and block prompt injection.

When an API key is configured, the rule decision is optionally refined by the
model-backed verifier (``llm_client.LLMClassifier``); without a key the router
stays fully deterministic.
"""
from typing import Dict, Any

from .security_scam_agent import SecurityScamAgent
from .urgency_priority_agent import UrgencyPriorityAgent
from .spam_forward_agent import SpamForwardAgent
from .promotion_agent import PromotionAgent
from .multimodal_media_agent import MultimodalMediaAgent
from .digest_casual_agent import DigestCasualAgent
from .historical_evidence_agent import HistoricalEvidenceAgent
from tools import ToolRegistry
from guardrails import MaxIterationGuardrail, SchemaValidatorGuardrail, PromptInjectionGuardrail
from media_analyzer import MediaAnalyzer
from llm_client import LLMClassifier
from prompts import MODEL_CLASSIFIER_SYSTEM_PROMPT


class OrchestratorAgent:
    """Master agent coordinating sub-agent workflows and consensus."""

    def __init__(self, context_db: Dict[str, Any]):
        self.context_db = context_db
        self.tool_registry = ToolRegistry(context_db)
        self.iteration_guardrail = MaxIterationGuardrail()
        self.media_analyzer = MediaAnalyzer()

        self.evidence_agent = HistoricalEvidenceAgent(context_db)
        self.security_agent = SecurityScamAgent(context_db, self.media_analyzer)
        self.urgency_agent = UrgencyPriorityAgent(context_db)
        self.spam_agent = SpamForwardAgent(context_db)
        self.promo_agent = PromotionAgent(context_db)
        self.media_agent = MultimodalMediaAgent(context_db, self.media_analyzer)
        self.digest_agent = DigestCasualAgent(context_db)
        self.llm = LLMClassifier()

    def route(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Route a message: rule pipeline first, then optional model refinement.

        ``_route_rules`` produces a deterministic candidate decision. When an
        API key is configured the candidate, message, context, and evidence are
        sent to the LLM verifier, which emits the final decision. Any LLM
        failure falls back to the rule decision unchanged.
        """
        op, context = self._route_rules(msg)
        return self._model_refine(msg, context, op)

    def _model_refine(self, msg: Dict[str, Any], context: Dict[str, Any], op: Dict[str, Any]) -> Dict[str, Any]:
        """Optional model-backed verification of the rule decision."""
        if self.llm is None or not self.llm.available:
            return op
        refined = self.llm.classify(MODEL_CLASSIFIER_SYSTEM_PROMPT, self._build_llm_payload(msg, context, op))
        if refined is None:
            return op
        refined["message_id"] = op.get("message_id")
        refined["evidence_message_ids"] = op.get("evidence_message_ids", "none")
        conf = float(refined.get("confidence", op.get("confidence", 0.85)))
        refined["confidence"] = round(min(0.95, max(0.75, conf)), 2)
        return refined

    def _build_llm_payload(self, msg: Dict[str, Any], context: Dict[str, Any], op: Dict[str, Any]) -> str:
        """Compact JSON context so the model can reason over the full signal."""
        import json
        detail = self.evidence_agent.rag_pipeline.retrieve_evidence_detail(msg)
        safe = lambda v: str(v)[:2000] if v is not None else ""
        payload = {
            "message": {
                "message_id": msg.get("message_id"),
                "conversation_type": msg.get("conversation_type"),
                "group_id": msg.get("group_id"),
                "business_id": msg.get("business_id"),
                "sender_user_id": msg.get("sender_user_id"),
                "media_type": msg.get("media_type"),
                "media_id": msg.get("media_id"),
                "forwarded_count": msg.get("forwarded_count"),
                "message_text": safe(msg.get("message_text")),
                "media_text": safe(context.get("media_text")),
            },
            "user": {
                "user_id": msg.get("user_id"),
                "job_role": safe(context.get("user_info", {}).get("job_role")),
                "notification_pref": safe(context.get("user_info", {}).get("notification_preference")),
                "group_muted": context.get("user_group_muted"),
            },
            "group": {
                "name": safe(context.get("group_info", {}).get("name")),
                "is_announcement": context.get("group_info", {}).get("is_announcement_group"),
            },
            "business": {
                "name": safe(context.get("biz_info", {}).get("display_name")),
                "verified": context.get("biz_info", {}).get("verified"),
                "category": safe(context.get("biz_info", {}).get("category")),
                "reports_30d": context.get("biz_info", {}).get("user_reports_30d"),
                "opted_in": context.get("user_biz_info", {}).get("opted_in"),
            },
            "evidence": {
                "evidence_message_ids": detail["evidence_ids"],
                "score": detail["score"],
                "snippets": detail["snippets"],
            },
            "candidate_decision": {
                "action": op.get("action"),
                "message_type": op.get("message_type"),
                "reason": op.get("reason"),
                "confidence": op.get("confidence"),
            },
        }
        return json.dumps(payload, ensure_ascii=False, default=str)

    def _route_rules(self, msg: Dict[str, Any]) -> tuple:
        """Deterministic rule-pipeline routing; returns ``(decision, context)``."""
        message_id = msg.get("message_id")
        user_id = msg.get("user_id")
        group_id = msg.get("group_id")
        business_id = msg.get("business_id")
        sender_id = msg.get("sender_user_id")

        users_map = self.context_db.get("users_map", {})
        groups_map = self.context_db.get("groups_map", {})
        group_members_map = self.context_db.get("group_members_map", {})
        business_map = self.context_db.get("business_map", {})
        user_biz_map = self.context_db.get("user_biz_map", {})

        user_info = users_map.get(user_id, {})
        group_info = groups_map.get(group_id, {})

        user_group_muted = 0
        if group_id and (group_id, user_id) in group_members_map:
            user_group_muted = int(group_members_map[(group_id, user_id)].get("group_muted_by_user", 0) or 0)

        media_text = ""
        if msg.get("media_id"):
            media_text = self.media_analyzer.get_media_text(msg.get("media_id"))

        context = {
            "user_info": user_info,
            "group_info": group_info,
            "sender_member_info": group_members_map.get((group_id, sender_id), {}),
            "biz_info": business_map.get(business_id, {}),
            "user_biz_info": user_biz_map.get((user_id, business_id), {}),
            "user_group_muted": user_group_muted,
            "media_text": media_text,
            "iterations": 0,
        }

        # Step 1: Historical Evidence Agent (RAG)
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        evidence_ids = self.evidence_agent.process(msg, context).get("evidence_message_ids", "none")
        context["evidence_ids"] = evidence_ids

        # Step 2: Prompt injection + Security & Scam filter (highest priority)
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        op = self.security_agent.process(msg, context)
        if op:
            return self._finalize(op, message_id, evidence_ids, context), context

        # Step 3: Urgency, verified-business transactional updates, time-sensitive ops
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        op = self.urgency_agent.process(msg, context)
        if op:
            return self._finalize(op, message_id, evidence_ids, context), context

        # Step 4: Forward chains, greeting chains, spam forwarding
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        op = self.spam_agent.process(msg, context)
        if op:
            return self._finalize(op, message_id, evidence_ids, context), context

        # Step 5: Business promotions & opted-out marketing
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        op = self.promo_agent.process(msg, context)
        if op:
            return self._finalize(op, message_id, evidence_ids, context), context

        # Step 6: Multimodal media (voice notes / image posters)
        self.iteration_guardrail.check_iteration(context["iterations"])
        context["iterations"] += 1
        op = self.media_agent.process(msg, context)
        if op:
            return self._finalize(op, message_id, evidence_ids, context), context

        # Step 7: Digest & casual chat fallback
        op = self.digest_agent.process(msg, context)
        return self._finalize(op, message_id, evidence_ids, context), context

    def _finalize(self, op: Dict[str, Any], message_id: str, evidence_ids: str, context: Dict[str, Any]) -> Dict[str, Any]:
        op["message_id"] = message_id
        op["evidence_message_ids"] = evidence_ids
        op["confidence"] = self._calibrate_confidence(float(op.get("confidence", 0.85)), context)
        return SchemaValidatorGuardrail.validate_decision(op)

    def _calibrate_confidence(self, base_conf: float, context: Dict[str, Any]) -> float:
        """Recalibrate the agent's branch prior against real evidence strength.

        Sub-agents supply a branch prior (rule specificity). The historical
        evidence blend score is a genuine corroboration signal: strong evidence
        lifts confidence, missing evidence discounts it. This makes the
        reported Brier score reflect actual evidence quality instead of
        hardcoded per-branch constants.
        """
        ev_score = context.get("evidence_score")
        if ev_score is None:
            conf = base_conf - 0.03
        else:
            conf = base_conf + 0.05 * float(ev_score) - 0.02
        return round(min(0.95, max(0.75, conf)), 2)
