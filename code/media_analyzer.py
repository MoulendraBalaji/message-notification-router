"""
Multimodal Media Analyzer
-------------------------
Gives every agent real visibility into image and voice-note content.

- Voice notes are transcribed with Whisper ASR (or a fallback recognizer).
- Images are inspected with OCR (RapidOCR / pytesseract) and lightweight
  computer-vision features that distinguish text posters/documents from photos.

Results are cached in ``dataset/media_analysis_cache.json`` so the routing
pipeline is deterministic, fast, and reproducible. The cache is produced by
``build_media_cache.py`` directly from the provided ``dataset/media`` files and
is keyed only by media_id -- decisions are never hardcoded to specific IDs.
"""
import json
import os
from typing import Dict, Optional, Any

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')
CACHE_PATH = os.path.join(DATA_DIR, 'media_analysis_cache.json')

_EMPTY_ENTRY: Dict[str, Any] = {"kind": "unknown", "text": "", "features": {}}


class MediaAnalyzer:
    """Loads and serves analysed content for image and voice-note media."""

    def __init__(self, cache_path: Optional[str] = None):
        self._cache: Dict[str, Dict[str, Any]] = {}
        path = cache_path or CACHE_PATH
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    self._cache = json.load(fh)
            except (OSError, ValueError):
                self._cache = {}

    def has_media(self, media_id: Optional[str]) -> bool:
        if not media_id:
            return False
        return str(media_id) in self._cache

    def get_media_text(self, media_id: Optional[str]) -> str:
        """Returns ASR transcript (voice) or OCR text (image) for a media item."""
        if not media_id:
            return ""
        entry = self._cache.get(str(media_id), _EMPTY_ENTRY)
        return str(entry.get("text") or "").strip()

    def get_media_kind(self, media_id: Optional[str]) -> str:
        if not media_id:
            return "unknown"
        entry = self._cache.get(str(media_id), _EMPTY_ENTRY)
        return str(entry.get("kind") or "unknown")

    def get_image_features(self, media_id: Optional[str]) -> Dict[str, Any]:
        if not media_id:
            return {}
        entry = self._cache.get(str(media_id), _EMPTY_ENTRY)
        return entry.get("features") or {}

    def is_text_heavy_image(self, media_id: Optional[str]) -> bool:
        """True when an image carries detectable textual/OCR content."""
        text = self.get_media_text(media_id)
        if len(text) >= 12:
            return True
        features = self.get_image_features(media_id)
        density = features.get("text_like_density", features.get("edge_density", 0))
        return isinstance(density, (int, float)) and density > 0.08
