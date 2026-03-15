"""Sentiment analysis protocol and result data types."""

from tiltometer.analysis.emotion_mapping import (
    EMOTION_MAPPING,
    TARGET_EMOTIONS,
    compute_arousal,
    compute_valence,
    map_emotions,
)
from tiltometer.analysis.fused_analyzer import FusedAnalyzer
from tiltometer.analysis.huggingface import HuggingFaceAnalyzer
from tiltometer.analysis.protocol import (
    EmotionScore,
    SentimentAnalyzer,
    SentimentResult,
)
from tiltometer.analysis.ser_protocol import (
    AudioEmotionAnalyzer,
    AudioEmotionResult,
    AudioEmotionScore,
)
from tiltometer.analysis.ser_wav2vec2 import Wav2Vec2EmotionAnalyzer

__all__ = [
    "EMOTION_MAPPING",
    "TARGET_EMOTIONS",
    "AudioEmotionAnalyzer",
    "AudioEmotionResult",
    "AudioEmotionScore",
    "EmotionScore",
    "FusedAnalyzer",
    "HuggingFaceAnalyzer",
    "SentimentAnalyzer",
    "SentimentResult",
    "Wav2Vec2EmotionAnalyzer",
    "compute_arousal",
    "compute_valence",
    "map_emotions",
]
