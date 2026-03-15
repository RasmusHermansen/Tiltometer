"""Tests for SER emotion mapping from wav2vec2 labels to 8 targets."""

from __future__ import annotations

from tiltometer.analysis.emotion_mapping import TARGET_EMOTIONS
from tiltometer.analysis.ser_emotion_mapping import (
    SER_EMOTION_MAPPING,
    SER_LABELS,
    map_ser_emotions,
)


class TestSEREmotionMapping:
    """Tests for map_ser_emotions function."""

    def test_all_ser_labels_have_mappings(self) -> None:
        """Every SER label has a mapping entry."""
        for label in SER_LABELS:
            assert label in SER_EMOTION_MAPPING, f"Missing mapping for {label}"

    def test_all_mapping_targets_are_valid(self) -> None:
        """All mapping targets are in TARGET_EMOTIONS."""
        for ser_label, mappings in SER_EMOTION_MAPPING.items():
            for target, _ in mappings:
                assert target in TARGET_EMOTIONS, (
                    f"SER label {ser_label!r} maps to unknown target {target!r}"
                )

    def test_output_has_8_emotions(self) -> None:
        """map_ser_emotions returns exactly 8 EmotionScores."""
        scores = {"angry": 0.5, "neutral": 0.5}
        result = map_ser_emotions(scores)
        assert len(result) == 8

    def test_output_order_matches_target_emotions(self) -> None:
        """Output order matches TARGET_EMOTIONS."""
        scores = {"happy": 1.0}
        result = map_ser_emotions(scores)
        for i, emotion in enumerate(TARGET_EMOTIONS):
            assert result[i].emotion == emotion

    def test_angry_maps_to_anger_and_frustration(self) -> None:
        """Angry SER label contributes to anger and frustration."""
        scores = {"angry": 1.0}
        result = map_ser_emotions(scores)
        result_dict = {e.emotion: e.score for e in result}
        assert result_dict["anger"] == 1.0
        assert result_dict["frustration"] == 0.5

    def test_fearful_maps_to_anxiety_and_confusion(self) -> None:
        """Fearful SER label contributes to anxiety and confusion."""
        scores = {"fearful": 1.0}
        result = map_ser_emotions(scores)
        result_dict = {e.emotion: e.score for e in result}
        assert result_dict["anxiety"] == 1.0
        assert result_dict["confusion"] == 0.3

    def test_neutral_spreads_evenly(self) -> None:
        """Neutral SER label spreads 0.1 to each target."""
        scores = {"neutral": 1.0}
        result = map_ser_emotions(scores)
        result_dict = {e.emotion: e.score for e in result}
        for target in TARGET_EMOTIONS:
            assert abs(result_dict[target] - 0.1) < 1e-6

    def test_empty_scores_returns_zeros(self) -> None:
        """Empty input returns all zeros."""
        result = map_ser_emotions({})
        for e in result:
            assert e.score == 0.0

    def test_scores_are_clamped_to_unit(self) -> None:
        """Scores are clamped to [0.0, 1.0]."""
        # Disgust (0.8 frustration) + sad (0.6 frustration) = 1.4 before clamp
        scores = {"disgust": 1.0, "sad": 1.0}
        result = map_ser_emotions(scores)
        result_dict = {e.emotion: e.score for e in result}
        assert result_dict["frustration"] <= 1.0

    def test_unknown_label_ignored(self) -> None:
        """Unknown SER labels are silently ignored."""
        scores = {"unknown_label": 1.0}
        result = map_ser_emotions(scores)
        for e in result:
            assert e.score == 0.0

    def test_multiple_labels_accumulate(self) -> None:
        """Multiple SER labels accumulate in the same target."""
        # angry -> anger=1.0, disgust -> anger=0.6
        scores = {"angry": 0.5, "disgust": 0.5}
        result = map_ser_emotions(scores)
        result_dict = {e.emotion: e.score for e in result}
        expected = 0.5 * 1.0 + 0.5 * 0.6  # = 0.8
        assert abs(result_dict["anger"] - expected) < 1e-6
