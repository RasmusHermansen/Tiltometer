# Integration Notes — Event Bus Contracts

## Event Types

All events use `dict[str, Any]` payloads published via `EventBus.publish()`.

### `sentiment.analyzed`

Published by: Sentiment analysis pipeline (after `SentimentAnalyzer.analyze()`)
Subscribed by: Influence engine, persistence layer, API/WebSocket broadcaster

```python
{
    "speaker_id": str,          # Unique speaker identifier
    "text": str,                # Transcribed text that was analyzed
    "timestamp": float,         # Unix timestamp of the analysis
    "emotions": [               # List of 8 target emotion scores
        {"emotion": str, "score": float},  # e.g., {"emotion": "joy", "score": 0.85}
        ...
    ],
    "valence": float,           # -1.0 (negative) to 1.0 (positive)
    "arousal": float,           # 0.0 (calm) to 1.0 (excited)
    "primary_emotion": str,     # Dominant emotion by score
    "confidence": float,        # Overall analysis confidence (0.0–1.0)
    "model_name": str,          # Model identifier used
}
```

### `influence.updated`

Published by: Influence engine (after recalculating speaker scores)
Subscribed by: Persistence layer, API/WebSocket broadcaster

```python
{
    "speaker_id": str,          # Speaker whose influence was updated
    "mood_shift_score": float,  # Magnitude of group mood change after speaker talks
    "consistency_score": float, # 1 / (1 + stdev(valence_history))
    "dominance_score": float,   # 0.5*|mood_shift| + 0.3*consistency + 0.2*frequency
    "polarity": float,          # Sign of mood_shift (+1 uplifting, -1 dampening)
    "timestamp": float,         # Unix timestamp
}
```

### `session.started`

Published by: Main application on pipeline startup
Subscribed by: Persistence layer, API/WebSocket broadcaster

```python
{
    "session_id": str,          # Unique session identifier
    "timestamp": float,         # Unix timestamp
    "audio_source": str,        # "discord" or "microphone"
}
```

### `session.stopped`

Published by: Main application on pipeline shutdown
Subscribed by: Persistence layer, API/WebSocket broadcaster

```python
{
    "session_id": str,          # Matching session_id from session.started
    "timestamp": float,         # Unix timestamp
    "reason": str,              # "user_request", "error", "disconnect"
}
```

## Data Flow

```
AudioSource
    → AudioStream (yields AudioChunk + AudioChunkMeta)
        → Normalizer (48kHz stereo → 16kHz mono float32)
            → VAD (speech segmentation, 0.3–15s windows)
                → TranscriptionEngine.transcribe(chunk, sample_rate)
                    → TranscriptionResult
                        → SentimentAnalyzer.analyze(text)
                            → SentimentResult
                                → EventBus.publish("sentiment.analyzed", payload)
                                    → InfluenceDimension.analyze(speaker_states)
                                        → EventBus.publish("influence.updated", payload)
                                    → SessionRepository.store_sentiment(...)
                                    → WebSocket broadcast
```

## Publisher / Subscriber Mapping

| Component | Publishes | Subscribes To |
|-----------|-----------|---------------|
| Main app | `session.started`, `session.stopped` | — |
| Sentiment pipeline | `sentiment.analyzed` | — |
| Influence engine | `influence.updated` | `sentiment.analyzed` |
| Persistence | — | `sentiment.analyzed`, `influence.updated`, `session.*` |
| API/WebSocket | — | `sentiment.analyzed`, `influence.updated`, `session.*` |

## Protocol ↔ Event Mapping

The event payloads are designed to be serializable from protocol result types:

- `SentimentResult` → `sentiment.analyzed` payload (add `speaker_id`, `timestamp` from pipeline context)
- Influence scores → `influence.updated` payload (computed from `InfluenceDimension.analyze()` results)
- `SessionRepository` accepts `dict[str, Any]` — receives event payloads directly, no conversion needed
