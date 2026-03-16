"""Pure aggregation functions for session data analysis.

All functions operate on lists of event dictionaries and produce
aggregated summaries. They are stateless and testable in isolation.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "do",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "so",
        "than",
        "that",
        "the",
        "them",
        "then",
        "they",
        "this",
        "to",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


def compute_word_frequency(
    events: Sequence[dict[str, Any]],
    min_length: int = 2,
    stop_words: frozenset[str] | None = None,
) -> list[tuple[str, int]]:
    """Compute word frequency from sentiment events.

    Args:
        events: List of sentiment event dicts, each with a 'text' key.
        min_length: Minimum word length to include.
        stop_words: Words to exclude. Defaults to STOP_WORDS.

    Returns:
        List of (word, count) tuples sorted by count descending.
    """
    if stop_words is None:
        stop_words = STOP_WORDS

    counter: Counter[str] = Counter()
    for event in events:
        text = event.get("text", "")
        if not isinstance(text, str):
            continue
        for word in text.lower().split():
            cleaned = "".join(c for c in word if c.isalnum())
            if len(cleaned) >= min_length and cleaned not in stop_words:
                counter[cleaned] += 1

    return counter.most_common()


def compute_emotion_distribution(
    events: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Compute emotion distribution as proportions across events.

    Args:
        events: List of sentiment event dicts, each with an 'emotions' key
            containing a list of {emotion, score} dicts.

    Returns:
        Mapping of emotion name to proportion (0.0-1.0).
    """
    totals: dict[str, float] = {}
    for event in events:
        emotions = event.get("emotions", [])
        if not isinstance(emotions, list):
            continue
        for em in emotions:
            if isinstance(em, dict) and "emotion" in em and "score" in em:
                name = str(em["emotion"])
                score = float(em["score"])
                totals[name] = totals.get(name, 0.0) + score

    grand_total = sum(totals.values())
    if grand_total == 0:
        return {}

    return {name: val / grand_total for name, val in totals.items()}


def compute_speaker_stats(
    events: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute per-speaker statistics from sentiment events.

    Args:
        events: List of sentiment event dicts with speaker_id, valence,
            and primary_emotion keys.

    Returns:
        Mapping of speaker_id to stats dict with utterance_count,
        avg_valence, and dominant_emotion.
    """
    speakers: dict[str, dict[str, Any]] = {}

    for event in events:
        sid = event.get("speaker_id")
        if not isinstance(sid, str):
            continue

        if sid not in speakers:
            speakers[sid] = {
                "utterance_count": 0,
                "valence_sum": 0.0,
                "emotion_counts": Counter(),
            }

        stats = speakers[sid]
        count: int = int(stats["utterance_count"]) + 1
        stats["utterance_count"] = count
        valence = event.get("valence", 0.0)
        stats["valence_sum"] = float(stats["valence_sum"]) + float(valence)

        emotion = event.get("primary_emotion")
        if isinstance(emotion, str):
            em_counter: Counter[str] = stats["emotion_counts"]
            em_counter[emotion] += 1

    result: dict[str, dict[str, Any]] = {}
    for sid, stats in speakers.items():
        count = int(stats["utterance_count"])
        valence_sum = float(stats["valence_sum"])
        em_counter = stats["emotion_counts"]
        assert isinstance(em_counter, Counter)
        dominant = em_counter.most_common(1)[0][0] if em_counter else None
        result[sid] = {
            "utterance_count": count,
            "avg_valence": valence_sum / count if count > 0 else 0.0,
            "dominant_emotion": dominant,
        }

    return result


def compute_influence_summary(
    influence_events: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute per-speaker influence summary from influence events.

    Args:
        influence_events: List of influence event dicts with speaker_id,
            dominance_score, mood_shift_score, consistency_score, and
            polarity keys.

    Returns:
        List of speaker influence summaries sorted by avg dominance
        descending, each with speaker_id, avg_dominance, avg_mood_shift,
        avg_consistency, and polarity.
    """
    speakers: dict[str, dict[str, list[float]]] = {}

    for event in influence_events:
        sid = event.get("speaker_id")
        if not isinstance(sid, str):
            continue

        if sid not in speakers:
            speakers[sid] = {
                "dominance": [],
                "mood_shift": [],
                "consistency": [],
                "polarity": [],
            }

        s = speakers[sid]
        s["dominance"].append(float(event.get("dominance_score", 0.0)))
        s["mood_shift"].append(float(event.get("mood_shift_score", 0.0)))
        s["consistency"].append(float(event.get("consistency_score", 0.0)))
        s["polarity"].append(float(event.get("polarity", 0.0)))

    result: list[dict[str, Any]] = []
    for sid, s in speakers.items():
        n = len(s["dominance"])
        result.append(
            {
                "speaker_id": sid,
                "avg_dominance": sum(s["dominance"]) / n,
                "avg_mood_shift": sum(s["mood_shift"]) / n,
                "avg_consistency": sum(s["consistency"]) / n,
                "polarity": sum(s["polarity"]) / n,
            }
        )

    result.sort(key=lambda x: float(x["avg_dominance"]), reverse=True)
    return result
