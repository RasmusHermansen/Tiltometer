"""Mapping from GoEmotions 28-label output to 8 target emotions."""

from __future__ import annotations

from tiltometer.analysis.protocol import EmotionScore

# GoEmotions 28 labels (alphabetical as output by the model)
GOEMOTION_LABELS: list[str] = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]

# 8 target emotions (radar order: 0-3 healthy, 4-7 warning)
TARGET_EMOTIONS: list[str] = [
    "confidence",
    "excitement",
    "encouragement",
    "relief",
    "anxiety",
    "frustration",
    "anger",
    "confusion",
]

# Mapping: target_emotion -> [(source_label, weight), ...]
EMOTION_MAPPING: dict[str, list[tuple[str, float]]] = {
    "confidence": [
        ("pride", 1.0),
        ("optimism", 0.8),
        ("approval", 0.6),
    ],
    "excitement": [
        ("excitement", 1.0),
        ("joy", 0.8),
        ("amusement", 0.6),
    ],
    "encouragement": [
        ("caring", 1.0),
        ("admiration", 0.8),
        ("gratitude", 0.7),
        ("love", 0.6),
    ],
    "relief": [
        ("relief", 1.0),
        ("gratitude", 0.6),
        ("joy", 0.4),
    ],
    "anxiety": [
        ("fear", 1.0),
        ("nervousness", 0.9),
        ("embarrassment", 0.5),
    ],
    "frustration": [
        ("annoyance", 1.0),
        ("disappointment", 0.9),
        ("disapproval", 0.8),
    ],
    "anger": [
        ("anger", 1.0),
        ("disgust", 0.8),
        ("annoyance", 0.5),
    ],
    "confusion": [
        ("confusion", 1.0),
        ("surprise", 0.7),
        ("realization", 0.5),
    ],
}

# Positive/negative groupings for valence calculation
POSITIVE_EMOTIONS: set[str] = {"confidence", "excitement", "encouragement", "relief"}
NEGATIVE_EMOTIONS: set[str] = {"anxiety", "frustration", "anger", "confusion"}

# Per-emotion arousal weights (activation level)
AROUSAL_WEIGHTS: dict[str, float] = {
    "confidence": 0.3,
    "excitement": 1.0,
    "encouragement": 0.2,
    "relief": 0.1,
    "confusion": 0.3,
    "frustration": 0.7,
    "anxiety": 0.8,
    "anger": 1.0,
}


def map_emotions(raw_scores: dict[str, float]) -> list[EmotionScore]:
    """Map GoEmotions raw scores to 8 target emotions.

    For each target emotion, computes a weighted sum of source scores
    normalized by total weight.

    Args:
        raw_scores: Raw GoEmotions label scores (label -> probability).

    Returns:
        List of EmotionScore for each of the 8 target emotions.
    """
    results: list[EmotionScore] = []
    for target in TARGET_EMOTIONS:
        sources = EMOTION_MAPPING[target]
        total_weight = sum(w for _, w in sources)
        score = sum(raw_scores.get(src, 0.0) * w for src, w in sources) / total_weight
        results.append(EmotionScore(emotion=target, score=min(max(score, 0.0), 1.0)))
    return results


def compute_valence(emotions: list[EmotionScore]) -> float:
    """Compute valence from -1.0 (negative) to 1.0 (positive).

    Args:
        emotions: List of EmotionScore from map_emotions().

    Returns:
        Valence score between -1.0 and 1.0.
    """
    pos = sum(e.score for e in emotions if e.emotion in POSITIVE_EMOTIONS)
    neg = sum(e.score for e in emotions if e.emotion in NEGATIVE_EMOTIONS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def compute_arousal(emotions: list[EmotionScore]) -> float:
    """Compute arousal from 0.0 (calm) to 1.0 (excited).

    Uses per-emotion activation weights so high-arousal emotions
    (anger, excitement) contribute more than low-arousal ones (relief).

    Args:
        emotions: List of EmotionScore from map_emotions().

    Returns:
        Arousal score between 0.0 and 1.0.
    """
    if not emotions:
        return 0.0
    total_weight = 0.0
    weighted_sum = 0.0
    for e in emotions:
        w = AROUSAL_WEIGHTS.get(e.emotion, 0.0)
        weighted_sum += e.score * w
        total_weight += w
    if total_weight == 0.0:
        return 0.0
    return weighted_sum / total_weight
