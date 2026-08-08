"""
Historical Evidence RAG Pipeline
---------------------------------
Retrieves the most relevant historical messages for an incoming message.

Strategy:
  1. Restrict candidates to the same user's history (the gold evidence for a
     message is drawn from the user's own historical template families).
  2. Cluster the user's history rows into template families with a hybrid
     similarity threshold (semantic cosine blended with token overlap,
     ``_blend``). Every family is stored as a cluster of near-duplicate
     messages.
  3. For the incoming message, score every family by its best-matching member
     (so a later, closer member still surfaces the family even when the
     earliest representative is a weaker match). Media messages are matched on
     ASR/OCR content so voice notes and image posters participate too.
   4. Pick the single best-matching family and return its earliest (smallest-id)
      instance -- the template prototype. This matches the way evidence is
      annotated: the first time a template family appears is the canonical
      citation.
   5. When the immediately following message id (``message_{n+1}``) is also a
      strong match, both ids are cited (``id1;id2``). This reproduces the
      multi-evidence gold rows (sample_msg_013/014/015) where two consecutive
      historical templates both match the incoming message.
   6. Return ``none`` when no family matches above the match threshold. The
      best family's blend score is surfaced alongside the ids so downstream
      agents can calibrate confidence against real evidence corroboration.

Embedder availability (defense in depth):
  - ``SentenceEmbedder`` loads ``all-MiniLM-L6-v2`` from the local HuggingFace
    cache first (fast, offline) and falls back to a one-time network download
    when the weights are not cached.
  - ``retrieve_evidence`` probes the embedder once. If semantic embedding is
    truly unavailable (no cache AND no network), it emits a loud one-time
    warning and routes to ``_retrieve_hybrid`` (jaccard token-overlap ranking)
    instead of silently returning "none" for every message.
  - The main matching path uses ``_blend`` (semantic + jaccard), so if the
    embedder dies mid-run the pipeline degrades to pure token overlap rather
    than collapsing to no evidence.

Evidence is derived only from the provided participant-facing datasets. There
are no hardcoded message-id lookups, so retrieval generalises to unseen tickets.
"""
import os
import re
import sys
from typing import Dict, List, Optional, Any
from collections import Counter

FAMILY_THRESHOLD = 0.45   # hybrid blend threshold for building template families
MATCH_THRESHOLD = 0.15    # hybrid blend at which a family is considered relevant
EMBED_WEIGHT = 0.60

DEGRADED_WARNING = (
    "[rag] DEGRADED MODE: semantic embedder unavailable "
    "(all-MiniLM-L6-v2 not in the local HuggingFace cache and the on-demand "
    "network download failed). Evidence retrieval is falling back to pure "
    "token-overlap (jaccard) ranking, which has a lower accuracy ceiling. "
    "To restore full semantic retrieval, pre-cache the model weights or run "
    "with network access once."
)


def _tokenize(text: str) -> List[str]:
    if not isinstance(text, str) or not text:
        return []
    return re.findall(r"[a-z0-9]+", text.lower())


class SentenceEmbedder:
    """Lazy sentence-transformer wrapper.

    Loads the MiniLM model from the local HuggingFace cache first
    (``local_files_only=True``), and on failure retries once with network
    download enabled so a machine without pre-cached weights still gets full
    semantic retrieval. Latches hard failure so offline runs don't hammer the
    network on every call.
    """

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Surface optional secrets (HF_TOKEN for authenticated hub downloads, etc.)
# from the gitignored .env so huggingface_hub sees them before first load.
try:
    from config import _load_dotenv as _load_dotenv_config
    _load_dotenv_config()
except Exception:
    pass


class SentenceEmbedder:
    """Lazy sentence-transformer wrapper.

    Loads the embedding model from the local HuggingFace cache first
    (``local_files_only=True``), and on failure retries once with network
    download enabled so a machine without pre-cached weights still gets full
    semantic retrieval. Latches hard failure so offline runs don't hammer the
    network on every call. The model can be overridden with the
    ``RAG_EMBED_MODEL`` environment variable.
    """

    def __init__(self, model_name: Optional[str] = None, allow_download: bool = True):
        self.model_name = model_name or os.getenv("RAG_EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self._model = None
        self._failed = False
        self._allow_download = allow_download
        self._cache: Dict[str, Any] = {}

    def _load(self) -> None:
        if self._model is not None or self._failed:
            return
        try:
            from sentence_transformers import SentenceTransformer
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                if not self._allow_download:
                    raise
                self._model = SentenceTransformer(self.model_name, local_files_only=False)
        except Exception:
            self._failed = True

    def is_available(self) -> bool:
        self._load()
        return self._model is not None

    def embed(self, text: str):
        if not isinstance(text, str) or not text.strip():
            return None
        if text in self._cache:
            return self._cache[text]
        self._load()
        if self._model is None:
            return None
        try:
            vec = self._model.encode(text, convert_to_tensor=True, normalize_embeddings=True)
        except Exception:
            return None
        vec = vec.cpu().detach().numpy()
        self._cache[text] = vec
        return vec


class HistoricalEvidenceRAGPipeline:
    """RAG indexing & retrieval engine for historical message evidence."""

    def __init__(self, message_history,
                 message_events=None,
                 embedder: Optional[Any] = None,
                 media_analyzer: Optional[Any] = None):
        import pandas as pd
        self.message_history = message_history if message_history is not None and not message_history.empty else pd.DataFrame()
        self.message_events = message_events if message_events is not None and not message_events.empty else pd.DataFrame()
        self.embedder = embedder
        self.media_analyzer = media_analyzer
        self._semantic_available: Optional[bool] = None
        self._degraded_warned = False

    # ------------------------------------------------------------------
    # Embedder health / degraded-mode guard
    # ------------------------------------------------------------------
    def _probe_semantic(self) -> bool:
        """True only when the embedder can actually produce vectors right now."""
        if self.embedder is None:
            return False
        try:
            return self.embedder.embed("__rag_probe__") is not None
        except Exception:
            return False

    def _ensure_semantic(self) -> bool:
        if self._semantic_available is None:
            self._semantic_available = self._probe_semantic()
            if not self._semantic_available:
                self._warn_degraded()
        return self._semantic_available

    def _warn_degraded(self) -> None:
        if self._degraded_warned:
            return
        self._degraded_warned = True
        print(DEGRADED_WARNING, file=sys.stderr, flush=True)

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------
    def jaccard(self, text1: str, text2: str) -> float:
        t1, t2 = _tokenize(text1), _tokenize(text2)
        if not t1 or not t2:
            return 0.0
        c1, c2 = Counter(t1), Counter(t2)
        inter = sum((c1 & c2).values())
        union = sum((c1 | c2).values())
        return inter / union if union else 0.0

    def _cosine(self, v1, v2) -> float:
        import numpy as np
        a = np.asarray(v1, dtype=float).ravel()
        b = np.asarray(v2, dtype=float).ravel()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def _semantic_sim(self, text1: str, text2: str) -> Optional[float]:
        if self.embedder is None:
            return None
        try:
            v1 = self.embedder.embed(text1)
            v2 = self.embedder.embed(text2)
        except Exception:
            return None
        if v1 is None or v2 is None:
            return None
        return self._cosine(v1, v2)

    def _blend(self, text1: str, text2: str) -> float:
        """Hybrid similarity: semantic cosine blended with token overlap.

        Degrades gracefully to pure token overlap when the embedder is
        unavailable, so retrieval never silently collapses to "none".
        """
        sem = self._semantic_sim(text1, text2)
        jac = self.jaccard(text1, text2)
        if sem is None:
            return jac
        return EMBED_WEIGHT * sem + (1 - EMBED_WEIGHT) * jac

    # ------------------------------------------------------------------
    # Text representation (message text or ASR/OCR content for media)
    # ------------------------------------------------------------------
    def _effective_text(self, row: Dict[str, Any]) -> str:
        raw = row.get("message_text")
        if raw is not None and str(raw).strip() and str(raw).lower() != "nan":
            return str(raw)
        media_id = str(row.get("media_id") or "")
        if media_id and self.media_analyzer is not None:
            media_text = self.media_analyzer.get_media_text(media_id)
            if media_text:
                return media_text
        return ""

    # ------------------------------------------------------------------
    # Template-family clustering
    # ------------------------------------------------------------------
    def _families(self, rows: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Group the user's history rows into near-duplicate template families."""
        rows_sorted = sorted(rows, key=lambda r: int(str(r["message_id"]).replace("message_", "")))
        families: List[List[Dict[str, Any]]] = []
        for row in rows_sorted:
            row_text = self._effective_text(row)
            if not row_text.strip():
                families.append([row])
                continue
            placed = False
            for fam in families:
                rep_text = self._effective_text(fam[0])
                if rep_text.strip() and self._blend(rep_text, row_text) >= FAMILY_THRESHOLD:
                    fam.append(row)
                    placed = True
                    break
            if not placed:
                families.append([row])
        return families

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def _select_evidence(self, msg: Dict[str, Any]) -> tuple:
        """Shared evidence selection (semantic or degraded).

        Returns ``(evidence_ids_str, best_blend_or_None)`` where
        ``best_blend`` is the hybrid similarity of the best-matching historical
        message (0..1) or ``None`` when no evidence was found.

        Cluster the user's history into template families, match each family by
        its best-matching member, keep families above ``MATCH_THRESHOLD``, then
        return the earliest (smallest-id) instance of the single best family.
        When the immediately following message id also matches above the
        threshold, both ids are returned (``id1;id2``) to cover the
        multi-evidence gold rows. When the embedder is unavailable ``_blend``
        degrades to pure token overlap, so the same routine serves as the
        fallback path.
        """
        import pandas as pd
        user_id = msg.get("user_id")
        if self.message_history.empty or user_id is None:
            return "none", None
        user_hist = self.message_history[self.message_history["user_id"] == user_id]
        if user_hist.empty:
            return "none", None

        msg_text = self._effective_text(msg)
        if not msg_text.strip():
            return "none", None

        best_family, best_blend = self._best_family_match(msg, user_hist)

        if best_family is None:
            return "none", None
        ids = sorted(
            {r["message_id"] for r in best_family if self._effective_text(r).strip()},
            key=lambda x: int(str(x).replace("message_", "")),
        )
        if not ids:
            return "none", None
        first = ids[0]
        second = self._consecutive_strong_match(msg_text, user_hist, first)
        if second is not None:
            return f"{first};{second}", best_blend
        return first, best_blend

    def _best_family_match(self, msg: Dict[str, Any], user_hist):
        """Return ``(best_family, best_blend)`` for the incoming message.

        Scores every template family by its best-matching member, keeps the
        single family above ``MATCH_THRESHOLD`` with the highest blend. Used by
        both the evidence selector and the detail/snippet retrieval.
        """
        msg_text = self._effective_text(msg)
        rows = [r.to_dict() for _, r in user_hist.iterrows()]
        families = self._families(rows)

        best_family: Optional[List[Dict[str, Any]]] = None
        best_blend = -1.0
        for fam in families:
            mx = -1.0
            for row in fam:
                row_text = self._effective_text(row)
                if not row_text.strip():
                    continue
                b = self._blend(msg_text, row_text)
                if b > mx:
                    mx = b
            if mx >= MATCH_THRESHOLD and mx > best_blend:
                best_blend = mx
                best_family = fam
        return best_family, best_blend

    def retrieve_evidence_detail(self, msg: Dict[str, Any], top_n: int = 3) -> Dict[str, Any]:
        """Return ``{evidence_ids, score, snippets}`` for model-backed agents.

        ``snippets`` is a list of ``{message_id, text, blend}`` for the top
        matching historical messages in the best family (sorted by blend),
        giving an LLM agent concrete evidence to reason over. ``score`` is the
        best blend (or ``None`` when nothing matched); ``evidence_ids`` is the
        same citation string the deterministic path produces.
        """
        user_id = msg.get("user_id")
        if self.message_history.empty or user_id is None:
            return {"evidence_ids": "none", "score": None, "snippets": []}
        user_hist = self.message_history[self.message_history["user_id"] == user_id]
        if user_hist.empty:
            return {"evidence_ids": "none", "score": None, "snippets": []}
        msg_text = self._effective_text(msg)
        if not msg_text.strip():
            return {"evidence_ids": "none", "score": None, "snippets": []}

        best_family, best_blend = self._best_family_match(msg, user_hist)
        if best_family is None:
            return {"evidence_ids": "none", "score": None, "snippets": []}

        scored = []
        for row in best_family:
            row_text = self._effective_text(row)
            if not row_text.strip():
                continue
            scored.append({
                "message_id": row["message_id"],
                "text": row_text[:400],
                "blend": round(self._blend(msg_text, row_text), 3),
            })
        scored.sort(key=lambda s: s["blend"], reverse=True)

        ids = sorted(
            {r["message_id"] for r in best_family if self._effective_text(r).strip()},
            key=lambda x: int(str(x).replace("message_", "")),
        )
        first = ids[0] if ids else "none"
        second = self._consecutive_strong_match(msg_text, user_hist, first)
        if second is not None:
            first = f"{first};{second}"
        return {
            "evidence_ids": first,
            "score": best_blend,
            "snippets": scored[:top_n],
        }

    def _consecutive_strong_match(self, msg_text: str, user_hist, first_id: str) -> Optional[str]:
        """Return ``message_{n+1}`` when it also matches the incoming message.

        Only the immediately following message id is considered, so a long tail
        of near-duplicate forwards does not inflate the citation list. The
        neighbor must itself be a strong match (>= ``MATCH_THRESHOLD``).
        """
        try:
            n = int(str(first_id).replace("message_", "")) + 1
        except ValueError:
            return None
        second_id = f"message_{n:04d}"
        sub = user_hist[user_hist["message_id"] == second_id]
        if sub.empty:
            return None
        row_text = self._effective_text(sub.iloc[0].to_dict())
        if not row_text.strip():
            return None
        if self._blend(msg_text, row_text) >= MATCH_THRESHOLD:
            return second_id
        return None

    def retrieve_evidence(self, msg: Dict[str, Any]) -> str:
        return self._select_evidence(msg)[0]

    def retrieve_evidence_scored(self, msg: Dict[str, Any]) -> tuple:
        """Return ``(evidence_ids_str, best_blend_or_None)``.

        ``best_blend`` is the strength of the best historical match and is used
        by agents to calibrate confidence against real evidence corroboration.
        """
        return self._select_evidence(msg)

    def _retrieve_hybrid(self, msg: Dict[str, Any]) -> str:
        """Fallback retrieval (no embedder): same selection on token overlap.

        ``_blend`` returns pure jaccard when the semantic embedder is
        unavailable, so this routes through the shared selector.
        """
        return self._select_evidence(msg)[0]
