# Backlog (ordered by priority)

Last updated: 2026-03-14

## Next Up

(No pending items — all levels complete)

## Completed

### Dashboard Polish & Audio Stream Visualization — 2026-03-14
- Backend: added AUDIO_ACTIVITY event, public `is_speaking` VAD property, audio activity callback in pipeline, websocket handler, wired in __main__.py
- Frontend: complete visual overhaul — glass header, animated dot-grid, scrolling canvas waveform, per-speaker level meters, keyed DOM reconciliation (no more innerHTML rebuilds), FLIP leaderboard animations, data pulse indicator, empty states with equalizer bars, in-place Chart.js dataset reconciliation with gradient fills, prefers-reduced-motion support
- 2 new tests (pipeline callback, websocket broadcast), 220 total tests, mypy strict, ruff clean

### 10. Integration & Polish (Level 10) — 2026-03-14
- `__main__.py` fully wired: CLI args (--file, --speaker-id), source selection, pipeline→worker→sentiment→influence→persistence chain, uvicorn server, graceful shutdown
- 5 end-to-end integration tests (real EventBus/Pipeline/VAD state machine/Worker/InfluenceEngine, mocked ML)
- 3 load tests (5 concurrent speakers, timing assertion, zero-error assertion)
- 197 total tests, mypy strict, ruff clean

### Post-Review Fixes (Levels 2–9) — 2026-03-14
- Fixed unbound `meta` variable in `processing/pipeline.py` when stream yields zero chunks
- Fixed XSS in `dashboard/app.js`: replaced `innerHTML +=` with `createElement`/`textContent`
- Fixed resource leak in `persistence/postgres.py`: close existing pool on double-init
- Fixed silent exception swallowing in `api/websocket.py`: log + narrow catch
- Added exponential backoff for WebSocket reconnect in `dashboard/app.js`
- Added empty-stream test in `tests/test_processing/test_pipeline.py`
- 189 total tests, mypy strict, ruff clean

### 3–9. All Implementations (Levels 2–9) — 2026-03-14
Implemented in parallel via 5 agent teams (Gary, Brenda, Keith, Denise, Gerald):
- **Gary — Audio Processing (#3):** FileAudioSource, normalizer (soxr), SileroVAD, AudioPipeline — 33 tests
- **Brenda — Transcription + Sentiment (#4, #5):** FasterWhisperEngine, TranscriptionWorker, emotion_mapping (28→8), HuggingFaceAnalyzer — 33 tests
- **Keith — Influence Engine (#6):** SpeakerInfluenceState (EMA, consistency), InfluenceEngine (event-driven) — 18 tests
- **Denise — API + Dashboard (#7, #8):** Pydantic schemas, ConnectionManager, REST routes, FastAPI factory, Chart.js dashboard — 29 tests
- **Gerald — Persistence + Discord (#9):** NullRepository, PostgresRepository (asyncpg), DiscordAudioSource (janus) — 32 tests
- 188 total tests, mypy strict, ruff clean

### 2. All Protocol Files (Level 1) — 2026-03-14
- `sources/base.py` (AudioChunk, AudioChunkMeta, AudioStream, AudioSource)
- `transcription/protocol.py` (WordTiming, TranscriptionResult, TranscriptionEngine)
- `analysis/protocol.py` (EmotionScore, SentimentResult, SentimentAnalyzer)
- `persistence/protocol.py` (SessionRepository)
- `influence/__init__.py` (InfluenceDimension)
- All `__init__.py` re-export files + empty inits for processing/api
- `plan/integration-notes.md` (event bus contracts, data flow, pub/sub mapping)
- 26 tests (dataclass creation/frozen, protocol conformance/non-conformance), all passing
- Quality gates: mypy strict, ruff, pytest all green

### 1. Foundation Setup (Level 0) — 2026-03-14
- `.gitignore`, `pyproject.toml` (uv + hatchling), `config.example.yaml`
- `config.py` (Pydantic Settings with YAML source, env override, 14 fields)
- `events.py` (async pub/sub, 4 event types, sequential + concurrent publish)
- `__init__.py`, `__main__.py` (stub), `tests/conftest.py`
- 14 tests (6 config, 8 events), all passing
- Claude hooks for ruff auto-format/lint on file edits
- Quality gates: mypy strict, ruff, pytest all green
