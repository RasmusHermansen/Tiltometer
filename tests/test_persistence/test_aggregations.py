"""Tests for aggregation functions."""

from __future__ import annotations

from tiltometer.persistence.aggregations import (
    STOP_WORDS,
    compute_emotion_distribution,
    compute_influence_summary,
    compute_speaker_stats,
    compute_word_frequency,
)


class TestComputeWordFrequency:
    """Tests for compute_word_frequency."""

    def test_basic_frequency(self) -> None:
        """Counts word frequency correctly."""
        events = [
            {"text": "hello world"},
            {"text": "hello there"},
        ]
        result = compute_word_frequency(events)
        freq_dict = dict(result)
        assert freq_dict["hello"] == 2
        assert freq_dict["world"] == 1
        assert freq_dict["there"] == 1

    def test_stop_words_filtered(self) -> None:
        """Stop words are excluded from results."""
        events = [{"text": "the cat is on the mat"}]
        result = compute_word_frequency(events)
        words = [w for w, _ in result]
        assert "the" not in words
        assert "is" not in words
        assert "on" not in words
        assert "cat" in words
        assert "mat" in words

    def test_min_length_filter(self) -> None:
        """Words shorter than min_length are excluded."""
        events = [{"text": "I am a big cat"}]
        result = compute_word_frequency(events, min_length=3)
        words = [w for w, _ in result]
        assert "am" not in words
        assert "big" in words
        assert "cat" in words

    def test_custom_stop_words(self) -> None:
        """Custom stop words override defaults."""
        events = [{"text": "hello world"}]
        result = compute_word_frequency(events, stop_words=frozenset({"hello"}))
        words = [w for w, _ in result]
        assert "hello" not in words
        assert "world" in words

    def test_sorted_by_count(self) -> None:
        """Results are sorted by count descending."""
        events = [
            {"text": "aaa bbb aaa ccc aaa bbb"},
        ]
        result = compute_word_frequency(events)
        assert result[0] == ("aaa", 3)
        assert result[1] == ("bbb", 2)
        assert result[2] == ("ccc", 1)

    def test_empty_events(self) -> None:
        """Empty event list returns empty result."""
        assert compute_word_frequency([]) == []

    def test_punctuation_stripped(self) -> None:
        """Punctuation is removed from words."""
        events = [{"text": "hello, world! great."}]
        result = compute_word_frequency(events)
        words = [w for w, _ in result]
        assert "hello" in words
        assert "world" in words
        assert "great" in words

    def test_case_insensitive(self) -> None:
        """Word counting is case-insensitive."""
        events = [{"text": "Hello hello HELLO"}]
        result = compute_word_frequency(events)
        assert dict(result)["hello"] == 3

    def test_missing_text_key(self) -> None:
        """Events without 'text' key are skipped."""
        events = [{"speaker_id": "user1"}]
        assert compute_word_frequency(events) == []

    def test_stop_words_constant(self) -> None:
        """STOP_WORDS contains expected common words."""
        assert "the" in STOP_WORDS
        assert "and" in STOP_WORDS
        assert "is" in STOP_WORDS


class TestComputeEmotionDistribution:
    """Tests for compute_emotion_distribution."""

    def test_basic_distribution(self) -> None:
        """Computes proportional distribution from emotion scores."""
        events = [
            {"emotions": [{"emotion": "joy", "score": 0.8}]},
            {"emotions": [{"emotion": "anger", "score": 0.2}]},
        ]
        result = compute_emotion_distribution(events)
        assert abs(result["joy"] - 0.8) < 0.001
        assert abs(result["anger"] - 0.2) < 0.001

    def test_proportions_sum_to_one(self) -> None:
        """All proportions sum to approximately 1.0."""
        events = [
            {
                "emotions": [
                    {"emotion": "joy", "score": 0.5},
                    {"emotion": "anger", "score": 0.3},
                    {"emotion": "fear", "score": 0.2},
                ]
            },
        ]
        result = compute_emotion_distribution(events)
        assert abs(sum(result.values()) - 1.0) < 0.001

    def test_empty_events(self) -> None:
        """Empty event list returns empty dict."""
        assert compute_emotion_distribution([]) == {}

    def test_no_emotions_key(self) -> None:
        """Events without emotions key are skipped."""
        events = [{"text": "hello"}]
        assert compute_emotion_distribution(events) == {}

    def test_multiple_events_accumulated(self) -> None:
        """Scores from multiple events are accumulated."""
        events = [
            {"emotions": [{"emotion": "joy", "score": 0.6}]},
            {"emotions": [{"emotion": "joy", "score": 0.4}]},
        ]
        result = compute_emotion_distribution(events)
        assert abs(result["joy"] - 1.0) < 0.001


class TestComputeSpeakerStats:
    """Tests for compute_speaker_stats."""

    def test_basic_stats(self) -> None:
        """Computes utterance count, avg valence, and dominant emotion."""
        events = [
            {
                "speaker_id": "user1",
                "valence": 0.5,
                "primary_emotion": "joy",
            },
            {
                "speaker_id": "user1",
                "valence": 0.3,
                "primary_emotion": "joy",
            },
            {
                "speaker_id": "user1",
                "valence": -0.2,
                "primary_emotion": "anger",
            },
        ]
        result = compute_speaker_stats(events)
        assert "user1" in result
        assert result["user1"]["utterance_count"] == 3
        assert abs(float(result["user1"]["avg_valence"]) - 0.2) < 0.001
        assert result["user1"]["dominant_emotion"] == "joy"

    def test_multiple_speakers(self) -> None:
        """Stats computed per speaker."""
        events = [
            {"speaker_id": "user1", "valence": 0.5, "primary_emotion": "joy"},
            {"speaker_id": "user2", "valence": -0.3, "primary_emotion": "anger"},
        ]
        result = compute_speaker_stats(events)
        assert len(result) == 2
        assert result["user1"]["utterance_count"] == 1
        assert result["user2"]["utterance_count"] == 1

    def test_empty_events(self) -> None:
        """Empty event list returns empty dict."""
        assert compute_speaker_stats([]) == {}

    def test_missing_speaker_id(self) -> None:
        """Events without speaker_id are skipped."""
        events = [{"valence": 0.5}]
        assert compute_speaker_stats(events) == {}


class TestComputeInfluenceSummary:
    """Tests for compute_influence_summary."""

    def test_basic_summary(self) -> None:
        """Computes averages across influence events."""
        events = [
            {
                "speaker_id": "user1",
                "dominance_score": 0.8,
                "mood_shift_score": 0.3,
                "consistency_score": 0.9,
                "polarity": 1.0,
            },
            {
                "speaker_id": "user1",
                "dominance_score": 0.6,
                "mood_shift_score": 0.1,
                "consistency_score": 0.7,
                "polarity": 1.0,
            },
        ]
        result = compute_influence_summary(events)
        assert len(result) == 1
        assert result[0]["speaker_id"] == "user1"
        assert abs(float(result[0]["avg_dominance"]) - 0.7) < 0.001
        assert abs(float(result[0]["avg_mood_shift"]) - 0.2) < 0.001

    def test_sorted_by_dominance(self) -> None:
        """Results sorted by avg dominance descending."""
        events = [
            {
                "speaker_id": "low",
                "dominance_score": 0.2,
                "mood_shift_score": 0.0,
                "consistency_score": 0.0,
                "polarity": 0.0,
            },
            {
                "speaker_id": "high",
                "dominance_score": 0.9,
                "mood_shift_score": 0.0,
                "consistency_score": 0.0,
                "polarity": 0.0,
            },
        ]
        result = compute_influence_summary(events)
        assert result[0]["speaker_id"] == "high"
        assert result[1]["speaker_id"] == "low"

    def test_empty_events(self) -> None:
        """Empty event list returns empty list."""
        assert compute_influence_summary([]) == []

    def test_missing_speaker_id(self) -> None:
        """Events without speaker_id are skipped."""
        events = [{"dominance_score": 0.5}]
        assert compute_influence_summary(events) == []
