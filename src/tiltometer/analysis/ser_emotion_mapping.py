"""Mapping from wav2vec2 SER labels to 8 target emotions."""

from __future__ import annotations

from tiltometer.analysis.emotion_mapping import TARGET_EMOTIONS
from tiltometer.analysis.protocol import EmotionScore

# wav2vec2 SER labels output by the model
SER_LABELS: list[str] = [
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
]

# Mapping: ser_label -> [(target_emotion, weight), ...]
SER_EMOTION_MAPPING: dict[str, list[tuple[str, float]]] = {
    "angry": [
        ("anger", 1.0),
        ("frustration", 0.5),
    ],
    "calm": [
        ("relief", 0.8),
        ("confidence", 0.5),
    ],
    "disgust": [
        ("anger", 0.6),
        ("frustration", 0.8),
    ],
    "fearful": [
        ("anxiety", 1.0),
        ("confusion", 0.3),
    ],
    "happy": [
        ("excitement", 0.8),
        ("encouragement", 0.4),
    ],
    "neutral": [
        ("confidence", 0.1),
        ("excitement", 0.1),
        ("encouragement", 0.1),
        ("relief", 0.1),
        ("anxiety", 0.1),
        ("frustration", 0.1),
        ("anger", 0.1),
        ("confusion", 0.1),
    ],
    "sad": [
        ("frustration", 0.6),
        ("anxiety", 0.4),
    ],
    "surprised": [
        ("confusion", 0.7),
        ("excitement", 0.4),
    ],
}


def map_ser_emotions(raw_scores: dict[str, float]) -> list[EmotionScore]:
    """Map wav2vec2 SER raw scores to 8 target emotions.

    For each target emotion, computes a weighted sum of SER scores
    that contribute to it.

    Args:
        raw_scores: Raw SER label scores (label -> probability).

    Returns:
        List of EmotionScore for each of the 8 target emotions.
    """
    # Accumulate contributions to each target emotion
    target_scores: dict[str, float] = {t: 0.0 for t in TARGET_EMOTIONS}

    for ser_label, ser_score in raw_scores.items():
        mappings = SER_EMOTION_MAPPING.get(ser_label, [])
        for target, weight in mappings:
            target_scores[target] += ser_score * weight

    return [
        EmotionScore(
            emotion=target,
            score=min(max(target_scores[target], 0.0), 1.0),
        )
        for target in TARGET_EMOTIONS
    ]
