"""Sentiment analysis protocol and result data types."""

from tiltometer.analysis.emotion_mapping import (
    EMOTION_MAPPING,
    TARGET_EMOTIONS,
    compute_arousal,
    compute_valence,
    map_emotions,
)
from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
from tiltometer.analysis.protocol import (
    EmotionScore,
    SentimentAnalyzer,
    SentimentResult,
)

__all__ = [
    "EMOTION_MAPPING",
    "TARGET_EMOTIONS",
    "EmotionScore",
    "HuggingFaceAnalyzer",
    "SentimentAnalyzer",
    "SentimentResult",
    "compute_arousal",
    "compute_valence",
    "map_emotions",
]
