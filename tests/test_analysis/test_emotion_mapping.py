"""Tests for emotion mapping functions and data."""

from __future__ import annotations

import pytest

from tiltometer.analysis.emotion_mapping import (
    EMOTION_MAPPING,
    GOEMOTION_LABELS,
    NEGATIVE_EMOTIONS,
    POSITIVE_EMOTIONS,
    TARGET_EMOTIONS,
    compute_arousal,
    compute_valence,
    map_emotions,
)
from tiltometer.analysis.protocol import EmotionScore


class TestTargetEmotions:
    """Tests for target emotion constants."""

    def test_target_emotions_count(self) -> None:
        """There are exactly 8 target emotions."""
        assert len(TARGET_EMOTIONS) == 8

    def test_all_mappings_have_valid_sources(self) -> None:
        """All source labels in EMOTION_MAPPING are valid GoEmotions labels."""
        for target, sources in EMOTION_MAPPING.items():
            assert target in TARGET_EMOTIONS, f"{target} not in TARGET_EMOTIONS"
            for source_label, weight in sources:
                assert source_label in GOEMOTION_LABELS, (
                    f"'{source_label}' (mapped from '{target}') not in GOEMOTION_LABELS"
                )
                assert 0.0 < weight <= 1.0

    def test_positive_negative_partition(self) -> None:
        """Positive and negative sets cover all target emotions."""
        all_emotions = POSITIVE_EMOTIONS | NEGATIVE_EMOTIONS
        assert all_emotions == set(TARGET_EMOTIONS)
        assert set() == POSITIVE_EMOTIONS & NEGATIVE_EMOTIONS


class TestMapEmotions:
    """Tests for the map_emotions function."""

    def test_map_emotions_all_zeros(self) -> None:
        """All target scores are 0.0 when no source scores are provided."""
        result = map_emotions({})
        assert len(result) == 8
        for emotion_score in result:
            assert emotion_score.score == 0.0

    def test_map_emotions_single_source(self) -> None:
        """A single active source emotion maps to its targets."""
        raw = {"joy": 0.9}
        result = map_emotions(raw)
        scores = {e.emotion: e.score for e in result}

        # joy maps to "joy" (weight 1.0) and "happiness" (weight 1.0)
        assert scores["joy"] > 0.0
        assert scores["happiness"] > 0.0
        # Fear should be 0
        assert scores["fear"] == 0.0

    def test_map_emotions_mixed(self) -> None:
        """Multiple active sources produce blended target scores."""
        raw = {
            "joy": 0.8,
            "anger": 0.6,
            "optimism": 0.5,
        }
        result = map_emotions(raw)
        scores = {e.emotion: e.score for e in result}

        assert scores["joy"] > 0.0
        assert scores["anger"] > 0.0
        assert scores["hope"] > 0.0
        # Sadness has no overlap with active sources
        assert scores["sadness"] == 0.0

    def test_map_emotions_clamped(self) -> None:
        """Scores are clamped to 0.0-1.0 range."""
        # Even with all sources at 1.0, result should not exceed 1.0
        raw = {label: 1.0 for label in GOEMOTION_LABELS}
        result = map_emotions(raw)
        for emotion_score in result:
            assert 0.0 <= emotion_score.score <= 1.0

    def test_map_emotions_preserves_order(self) -> None:
        """Returned emotions follow TARGET_EMOTIONS order."""
        result = map_emotions({})
        returned_order = [e.emotion for e in result]
        assert returned_order == TARGET_EMOTIONS


class TestComputeValence:
    """Tests for the compute_valence function."""

    def test_compute_valence_positive(self) -> None:
        """Positive emotions dominant produces positive valence."""
        emotions = [
            EmotionScore(emotion="joy", score=0.8),
            EmotionScore(emotion="happiness", score=0.7),
            EmotionScore(emotion="positivity", score=0.0),
            EmotionScore(emotion="hope", score=0.0),
            EmotionScore(emotion="negativity", score=0.1),
            EmotionScore(emotion="fear", score=0.0),
            EmotionScore(emotion="anger", score=0.0),
            EmotionScore(emotion="sadness", score=0.0),
        ]
        valence = compute_valence(emotions)
        assert valence > 0.0
        assert valence <= 1.0

    def test_compute_valence_negative(self) -> None:
        """Negative emotions dominant produces negative valence."""
        emotions = [
            EmotionScore(emotion="joy", score=0.0),
            EmotionScore(emotion="happiness", score=0.0),
            EmotionScore(emotion="positivity", score=0.0),
            EmotionScore(emotion="hope", score=0.0),
            EmotionScore(emotion="negativity", score=0.3),
            EmotionScore(emotion="fear", score=0.8),
            EmotionScore(emotion="anger", score=0.6),
            EmotionScore(emotion="sadness", score=0.5),
        ]
        valence = compute_valence(emotions)
        assert valence < 0.0
        assert valence >= -1.0

    def test_compute_valence_neutral(self) -> None:
        """No emotions produces 0.0 valence."""
        emotions = [
            EmotionScore(emotion="joy", score=0.0),
            EmotionScore(emotion="happiness", score=0.0),
            EmotionScore(emotion="positivity", score=0.0),
            EmotionScore(emotion="hope", score=0.0),
            EmotionScore(emotion="negativity", score=0.0),
            EmotionScore(emotion="fear", score=0.0),
            EmotionScore(emotion="anger", score=0.0),
            EmotionScore(emotion="sadness", score=0.0),
        ]
        valence = compute_valence(emotions)
        assert valence == 0.0

    def test_compute_valence_balanced(self) -> None:
        """Equal positive and negative scores produce 0.0 valence."""
        emotions = [
            EmotionScore(emotion="joy", score=0.5),
            EmotionScore(emotion="happiness", score=0.0),
            EmotionScore(emotion="positivity", score=0.0),
            EmotionScore(emotion="hope", score=0.0),
            EmotionScore(emotion="negativity", score=0.0),
            EmotionScore(emotion="fear", score=0.0),
            EmotionScore(emotion="anger", score=0.5),
            EmotionScore(emotion="sadness", score=0.0),
        ]
        valence = compute_valence(emotions)
        assert valence == 0.0


class TestComputeArousal:
    """Tests for the compute_arousal function."""

    def test_compute_arousal_basic(self) -> None:
        """Arousal is the mean of all emotion scores."""
        emotions = [
            EmotionScore(emotion="joy", score=0.4),
            EmotionScore(emotion="anger", score=0.6),
        ]
        arousal = compute_arousal(emotions)
        assert arousal == pytest.approx(0.5)

    def test_compute_arousal_empty(self) -> None:
        """Arousal is 0.0 for an empty list."""
        assert compute_arousal([]) == 0.0

    def test_compute_arousal_all_zeros(self) -> None:
        """Arousal is 0.0 when all scores are zero."""
        emotions = [EmotionScore(emotion=t, score=0.0) for t in TARGET_EMOTIONS]
        assert compute_arousal(emotions) == 0.0
