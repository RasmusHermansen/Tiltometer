# Tiltometer — Project Description & Architecture

## Context

Tiltometer is a self-hosted, real-time audio sentiment and influence analysis system. It captures live audio from group conversations (Discord voice channels and local microphone), transcribes speech per-speaker, classifies emotions, and computes influence scores — all within 5 seconds of speech. The output is a live dashboard and API showing who is joyful, fearful, negative, hopeful, etc., and who is shifting the group's mood.

---

## Project Description

**Tiltometer** listens to group conversations and answers: *how does each person feel, and who is influencing the group's emotional state?*

**Core capabilities:**
- Join a Discord voice channel via bot and receive per-user audio streams
- Capture audio from a local microphone for in-person or single-speaker analysis
- Transcribe speech in real-time using local Whisper (no cloud dependencies)
- Classify fine-grained emotions (joy, hope, fear, anger, sadness, etc.) per utterance
- Compute per-speaker influence scores based on how they shift group sentiment
- Stream results to a live web dashboard and REST API

**Key constraints:**
- Fully self-hosted — no cloud APIs required (all ML runs locally)
- End-to-end latency < 5 seconds from speech to sentiment on dashboard
- Single session / single machine for MVP
- Extensible to other audio sources and analysis backends

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Tiltometer Pipeline                         │
│                                                                    │
│  ┌──────────┐                                                      │
│  │  Discord  │──┐                                                  │
│  │  Bot      │  │  ┌────────────┐   ┌───────────┐   ┌───────────┐│
│  └──────────┘  ├──▶│ Processing │──▶│Transcribe │──▶│ Sentiment ││
│  ┌──────────┐  │  │ (normalize │   │ (faster-  │   │  Analyzer ││
│  │  Local   │──┘  │  + VAD)    │   │  whisper) │   │(HuggingFace││
│  │  Micro-  │     └────────────┘   └───────────┘   └─────┬─────┘│
│  │  phone   │                                             │      │
│  └──────────┘                                             │      │
│       │                                                   │      │
│  per-user or       16kHz mono       transcript       sentiment   │
│  single stream     float32 chunks   segments         results     │
│                                                          │        │
│                                                   ┌──────▼──────┐ │
│                                                   │  Event Bus  │ │
│                                                   └──┬───┬───┬──┘ │
│                                                      │   │   │    │
│                                            ┌─────────┘   │   └──┐ │
│                                            ▼             ▼      ▼ │
│                                       ┌────────┐  ┌────────┐ ┌──┐│
│                                       │Influence│  │WebSocket│ │DB││
│                                       │ Engine  │  │  Push   │ │  ││
│                                       └───┬────┘  └───┬────┘ └──┘│
│                                           │           │           │
│                                           ▼           ▼           │
│                                       Event Bus   Dashboard      │
│                                           │       + REST API      │
│                                           ▼                       │
│                                       WebSocket                   │
│                                        Push                       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Component Breakdown

### 1. Audio Source Layer (`tiltometer/sources/`)

**Responsibility:** Capture audio from external sources and emit normalized, per-speaker audio streams.

**Key files:**
- `base.py` — `AudioSource` and `AudioStream` protocols, `AudioChunk` and `AudioChunkMeta` dataclasses
- `discord.py` — Discord bot with custom `StreamingSink` subclass
- `microphone.py` — Local microphone capture via `sounddevice`

**Design:**
- `AudioSource` protocol produces one or more `AudioStream` objects (async iterators of `AudioChunk`)
- Discord: one stream per user (speaker_id = Discord user ID). No diarization needed.
- Microphone: single stream capturing from a local audio input device. `speaker_id` is configurable (defaults to a user-provided name or `None`). Single speaker assumed for MVP; diarization is a future extension.
- Custom Pycord `Sink` subclass overrides `write(data, user)` to push each 20ms frame into per-user `janus.Queue` (thread-safe sync→async bridge)
- Microphone uses `sounddevice` InputStream callback to push frames into a `janus.Queue` (same sync→async bridge pattern as Discord)

**Libraries:**
- `py-cord[voice]>=2.7.1` — built-in voice receive with per-user audio routing via SSRC
- `sounddevice>=0.5` — cross-platform microphone capture (PortAudio-based)

### 2. Audio Processing Layer (`tiltometer/processing/`)

**Responsibility:** Normalize audio format and segment speech using VAD.

**Key files:**
- `normalizer.py` — Convert any input PCM to 16kHz mono float32
- `vad.py` — Silero VAD wrapper for utterance segmentation
- `pipeline.py` — Wire source → normalizer → VAD → transcription queue

**Normalization chains:**
```
Discord:
  Opus 48kHz stereo → [Pycord decoder] → PCM int16 48kHz stereo
    → [stereo→mono via numpy] → PCM int16 48kHz mono
    → [resample via soxr] → PCM int16 16kHz mono
    → [int16→float32 / 32768] → float32 16kHz mono (Whisper-ready)

Microphone:
  sounddevice callback → PCM float32 (native rate, mono or stereo)
    → [stereo→mono if needed via numpy]
    → [resample via soxr to 16kHz] → float32 16kHz mono (Whisper-ready)
```

**VAD chunking strategy (Silero VAD):**
- Feed normalized audio to Silero VAD (speech probability per frame)
- On speech end (300ms silence): emit accumulated speech segment
- Safety cap: force-emit at 15 seconds of continuous speech
- Minimum segment: discard < 0.3 seconds (noise)
- Latency: ~1-5s from speech start to segment emission

**Libraries:** `numpy>=1.24`, `soxr>=0.3.7`, `silero-vad>=6.2`

### 3. Transcription Layer (`tiltometer/transcription/`)

**Responsibility:** Convert speech audio segments to text.

**Key files:**
- `protocol.py` — `TranscriptionEngine` protocol, `TranscriptionResult`, `WordTiming` dataclasses
- `faster_whisper.py` — Primary engine implementation
- `worker.py` — Async queue fan-in from multiple speakers, sequential GPU dispatch

**Design:**
- **Engine:** `faster-whisper` with `large-v3-turbo` model (809M params, ~3-4GB VRAM with int8_float16)
- **Inference:** `beam_size=1` (greedy), `condition_on_previous_text=False`, `vad_filter=False` (handled upstream)
- **Concurrency:** Single model instance, `asyncio.Queue` fan-in from all speakers, inference via `run_in_executor` (thread pool size=1)
- **Estimated latency:** 200-400ms per 3-second chunk on GPU
- **Fallback:** `small` model (244M params, ~2GB) for constrained GPUs

**Library:** `faster-whisper>=1.1.0`

### 4. Sentiment Analysis Layer (`tiltometer/analysis/`)

**Responsibility:** Classify emotions from transcribed text.

**Key files:**
- `protocol.py` — `SentimentAnalyzer` protocol, `SentimentResult`, `EmotionScore` dataclasses
- `huggingface.py` — Primary analyzer using GoEmotions model
- `emotion_mapping.py` — Map 28 GoEmotions labels → 8 target emotions

**Design:**
- **Model:** `SamLowe/roberta-base-go_emotions` (125M params, 28 emotion labels, multi-label)
- **Runs on CPU** by default (avoids GPU contention with Whisper; ~15-50ms inference per segment)
- **Emotion mapping:** GoEmotions 28 labels → 8 high-stakes target emotions via configurable weighted mapping. Top half (0-3) = healthy signals, bottom half (4-7) = warning signals. Opposing emotions sit across from each other on the radar.
- **Derived metrics:** `valence` (-1 to 1, net positive/negative) and `arousal` (0 to 1, weighted by per-emotion activation level)
- **Future:** `ClaudeAnalyzer` implementation using Anthropic API for richer analysis

**Target emotion taxonomy (radar order):**
| # | Target Emotion | Opposite | GoEmotions Sources (weight) |
|---|---|---|---|
| 0 | confidence | anxiety | pride (1.0), optimism (0.8), approval (0.6) |
| 1 | excitement | frustration | excitement (1.0), joy (0.8), amusement (0.6) |
| 2 | encouragement | anger | caring (1.0), admiration (0.8), gratitude (0.7), love (0.6) |
| 3 | relief | confusion | relief (1.0), gratitude (0.6), joy (0.4) |
| 4 | anxiety | confidence | fear (1.0), nervousness (0.9), embarrassment (0.5) |
| 5 | frustration | excitement | annoyance (1.0), disappointment (0.9), disapproval (0.8) |
| 6 | anger | encouragement | anger (1.0), disgust (0.8), annoyance (0.5) |
| 7 | confusion | relief | confusion (1.0), surprise (0.7), realization (0.5) |

**Library:** `transformers>=4.47`, `torch>=2.5`

### 5. Influence Engine (`tiltometer/influence/`)

**Responsibility:** Compute per-speaker influence scores from sentiment data.

**Key files:**
- `engine.py` — Subscribes to sentiment events, maintains speaker state, publishes influence updates
- `state.py` — `SpeakerInfluenceState` with EMA, history deques

**Algorithm:**
1. Track per-speaker valence EMA (alpha=0.3) and sentiment history (60s window)
2. After speaker A speaks, measure group valence shift in subsequent utterances
3. Compute `mood_shift_score` (how much group mood changes after speaker talks)
4. Compute `consistency_score` (1 / (1 + stdev(valence_history))) — stable emotional signal
5. Compute `dominance_score` = 0.5*|mood_shift| + 0.3*consistency + 0.2*speaking_frequency
6. Compute `polarity` — sign of mood_shift (positive = uplifting, negative = dampening)

**Extensibility:** `InfluenceDimension` protocol for future dimensions (speaking time, topic shifts, interruptions)

### 6. Event Bus (`tiltometer/events.py`)

**Responsibility:** Decouple analysis pipeline from delivery layer.

**Design:** Simple async callback-based pub/sub (~30 lines). Event types:
- `sentiment.analyzed` — new sentiment result available
- `influence.updated` — influence scores recalculated
- `session.started` / `session.stopped`

Subscribers: WebSocket broadcaster, persistence layer, REST API cache, influence engine.

### 7. API & WebSocket Layer (`tiltometer/api/`)

**Responsibility:** Serve data to dashboard and external consumers.

**Key files:**
- `app.py` — FastAPI application factory with lifespan (startup: load models, wire event bus)
- `routes.py` — REST endpoints
- `websocket.py` — WebSocket endpoint + ConnectionManager for broadcast

**REST endpoints:**
```
GET  /api/session              — session metadata
GET  /api/session/speakers     — speakers with influence scores
GET  /api/session/timeline     — sentiment events time-series
POST /api/session/start        — start session
POST /api/session/stop         — stop session
GET  /api/health               — health check
```

**WebSocket:** `WS /ws/dashboard` — pushes `sentiment_update` and `influence_update` JSON messages

**Library:** `fastapi>=0.115`, `uvicorn[standard]>=0.34`

### 8. Dashboard (`dashboard/`)

**Responsibility:** Live visualization of sentiment and influence.

**Technology:** Vanilla HTML/JS + Chart.js (CDN). No build step, served as static files by FastAPI.

**Layout:**
- Top: session status, elapsed time
- Left: per-speaker emotion radar chart (8 axes)
- Center: group valence timeline (line chart, one line per speaker + group average)
- Right: influence leaderboard (sorted by dominance, colored by polarity)
- Bottom: live transcript feed with emotion badges

### 9. Persistence Layer (`tiltometer/persistence/`)

**Responsibility:** Optionally store data for debugging/development.

**Design:** `SessionRepository` protocol with two implementations:
- `NullRepository` — no-op (default, persistence disabled)
- `PostgresRepository` — `asyncpg` with 2 tables (sentiment_events, influence_snapshots)

**Library:** `asyncpg>=0.30`

---

## Project Structure

```
tiltometer/
├── pyproject.toml
├── config.example.yaml
├── src/
│   └── tiltometer/
│       ├── __init__.py
│       ├── __main__.py              # Entry point
│       ├── config.py                # Pydantic Settings
│       ├── events.py                # EventBus + event type constants
│       │
│       ├── sources/
│       │   ├── __init__.py
│       │   ├── base.py              # AudioSource, AudioStream protocols
│       │   ├── discord.py           # DiscordAudioSource + StreamingSink
│       │   ├── microphone.py        # MicrophoneAudioSource (local mic via sounddevice)
│       │   └── file.py              # FileAudioSource (testing/replay)
│       │
│       ├── processing/
│       │   ├── __init__.py
│       │   ├── normalizer.py        # 48kHz stereo → 16kHz mono float32
│       │   ├── vad.py               # Silero VAD wrapper
│       │   └── pipeline.py          # Source → normalize → VAD → queue
│       │
│       ├── transcription/
│       │   ├── __init__.py
│       │   ├── protocol.py          # TranscriptionEngine protocol + types
│       │   ├── faster_whisper.py    # FasterWhisperEngine
│       │   └── worker.py            # Queue fan-in + GPU dispatch
│       │
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── protocol.py          # SentimentAnalyzer protocol + types
│       │   ├── huggingface.py       # HuggingFaceAnalyzer (GoEmotions)
│       │   └── emotion_mapping.py   # 28-label → 8-target mapping
│       │
│       ├── influence/
│       │   ├── __init__.py
│       │   ├── engine.py            # InfluenceEngine
│       │   └── state.py             # SpeakerInfluenceState
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── app.py               # FastAPI factory + lifespan
│       │   ├── routes.py            # REST endpoints
│       │   ├── websocket.py         # WS endpoint + ConnectionManager
│       │   └── schemas.py           # Pydantic response models
│       │
│       └── persistence/
│           ├── __init__.py
│           ├── protocol.py          # SessionRepository protocol
│           ├── postgres.py          # PostgresRepository
│           └── null.py              # NullRepository
│
├── dashboard/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── charts.js
│
└── tests/
    ├── conftest.py
    ├── test_processing/
    ├── test_transcription/
    ├── test_analysis/
    ├── test_influence/
    └── test_api/
```

---

## Latency Budget

| Stage | Time | Cumulative |
|---|---|---|
| Speech + 300ms silence detection | 1.0-5.0s | 1.0-5.0s |
| Normalization | <1ms | — |
| Queue wait (worst case, 5 speakers) | 0-1.6s | — |
| Whisper inference (3s chunk, beam=1) | 0.2-0.4s | — |
| Sentiment inference (CPU) | 0.015-0.05s | — |
| **Total (typical 2s utterance)** | **~2.5-3.5s** | <5s |

---

## Key Dependencies

```
py-cord[voice]>=2.7.1        # Discord bot + voice receive
sounddevice>=0.5              # Local microphone capture (PortAudio)
faster-whisper>=1.1.0         # Local STT (CTranslate2)
transformers>=4.47            # Sentiment models
torch>=2.5                    # ML runtime
fastapi>=0.115                # API framework
uvicorn[standard]>=0.34       # ASGI server
numpy>=1.24                   # Audio array ops
soxr>=0.3.7                   # Audio resampling
janus>=1.0                    # Thread<->async queue bridge
asyncpg>=0.30                 # PostgreSQL persistence
pydantic>=2.10                # Config + schemas
pydantic-settings>=2.7        # Env/YAML config loading
```

---

## Key Abstractions (swap points)

| Abstraction | Initial Implementation | Future Swap |
|---|---|---|
| `AudioSource` protocol | `DiscordAudioSource`, `MicrophoneAudioSource` | `VoIPSource` |
| `TranscriptionEngine` protocol | `FasterWhisperEngine` | `DeepgramEngine` |
| `SentimentAnalyzer` protocol | `HuggingFaceAnalyzer` | `ClaudeAnalyzer` |
| `SessionRepository` protocol | `NullRepository` / `PostgresRepository` | Other DBs if needed |
| `InfluenceDimension` protocol | `SentimentInfluence` | `SpeakingTimeInfluence`, `TopicInfluence` |

---

## Verification Plan

1. **Unit tests:** Each protocol has conformance tests; mock implementations for isolated testing
2. **Integration test:** `FileAudioSource` (WAV file) -> full pipeline -> verify sentiment output
3. **Manual test (Discord):** Bot joins Discord voice channel, speak, verify dashboard updates within 5s
4. **Manual test (Microphone):** Start with local mic source, speak, verify dashboard updates within 5s
5. **Load test:** Simulate 5 concurrent speakers with `FileAudioSource`, verify latency stays <5s
