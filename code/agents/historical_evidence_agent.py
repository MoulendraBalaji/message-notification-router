"""
Historical Evidence Agent
Retrieves historical message evidence IDs via RAG pipeline.
"""
from typing import Dict, Any
from .base_agent import BaseAgent
from rag import HistoricalEvidenceRAGPipeline, SentenceEmbedder
from media_analyzer import MediaAnalyzer

class HistoricalEvidenceAgent(BaseAgent):
    """Sub-agent responsible for RAG-based historical evidence retrieval."""

    def __init__(self, context_db: Dict[str, Any]):
        super().__init__(context_db)
        history_df = context_db.get("message_history")
        events_df = context_db.get("message_events")
        self.rag_pipeline = HistoricalEvidenceRAGPipeline(
            history_df,
            events_df,
            embedder=SentenceEmbedder(),
            media_analyzer=MediaAnalyzer(),
        )

    def process(self, msg: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Retrieves evidence IDs and the strength of the best match."""
        evidence_ids, evidence_score = self.rag_pipeline.retrieve_evidence_scored(msg)
        context["evidence_score"] = evidence_score
        return {
            "evidence_message_ids": evidence_ids,
            "evidence_score": evidence_score,
            "agent_name": "HistoricalEvidenceAgent"
        }
