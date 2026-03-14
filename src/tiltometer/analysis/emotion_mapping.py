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

# 8 target emotions used by the Tiltometer pipeline
TARGET_EMOTIONS: list[str] = [
    "joy",
    "happiness",
    "positivity",
    "hope",
    "negativity",
    "fear",
    "anger",
    "sadness",
]

# Mapping: target_emotion -> [(source_label, weight), ...]
EMOTION_MAPPING: dict[str, list[tuple[str, float]]] = {
    "joy": [
        ("joy", 1.0),
        ("amusement", 0.8),
        ("excitement", 0.7),
        ("relief", 0.5),
    ],
    "happiness": [
        ("joy", 1.0),
        ("amusement", 0.8),
        ("love", 0.7),
        ("gratitude", 0.6),
        ("pride", 0.5),
    ],
    "positivity": [
        ("admiration", 0.8),
        ("approval", 0.7),
        ("optimism", 0.8),
        ("caring", 0.6),
    ],
    "hope": [
        ("optimism", 1.0),
    ],
    "negativity": [
        ("annoyance", 0.8),
        ("disapproval", 0.7),
        ("disappointment", 0.8),
        ("disgust", 0.6),
    ],
    "fear": [
        ("fear", 1.0),
        ("nervousness", 0.7),
    ],
    "anger": [
        ("anger", 1.0),
        ("annoyance", 0.6),
        ("disgust", 0.5),
    ],
    "sadness": [
        ("sadness", 1.0),
        ("grief", 0.9),
        ("disappointment", 0.6),
        ("remorse", 0.7),
    ],
}

# Positive/negative groupings for valence calculation
POSITIVE_EMOTIONS: set[str] = {"joy", "happiness", "positivity", "hope"}
NEGATIVE_EMOTIONS: set[str] = {"negativity", "fear", "anger", "sadness"}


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

    Arousal is the mean of all emotion scores; higher scores indicate
    more emotional activation.

    Args:
        emotions: List of EmotionScore from map_emotions().

    Returns:
        Arousal score between 0.0 and 1.0.
    """
    if not emotions:
        return 0.0
    return sum(e.score for e in emotions) / len(emotions)
