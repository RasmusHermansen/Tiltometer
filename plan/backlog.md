# Backlog (ordered by priority)

Last updated: 2026-03-14

## Next Up

### 3. Audio Processing (Levels 2-4)
- **Files:** `sources/file.py`, `processing/normalizer.py`, `processing/vad.py`, `processing/pipeline.py` + tests
- **Dependency:** Protocols (2)
- **Scope:** 1 conversation
- **Notes:** FileAudioSource needed for all downstream testing. Normalizer and VAD can be implemented in parallel (Pattern C).

### 4. Transcription (Level 5)
- **Files:** `transcription/faster_whisper.py`, `transcription/worker.py` + tests
- **Dependency:** Audio Processing (3)
- **Scope:** 1 conversation
- **Notes:** Requires GPU for integration testing. Unit tests should mock the model.

### 5. Sentiment Analysis (Level 6)
- **Files:** `analysis/emotion_mapping.py`, `analysis/huggingface.py` + tests
- **Dependency:** Transcription (4) — for integration, but can be unit tested independently
- **Scope:** 1 conversation
- **Notes:** emotion_mapping is pure data, can be implemented first. HuggingFace analyzer needs the model downloaded for integration tests.

### 6. Influence Engine (Level 7)
- **Files:** `influence/engine.py`, `influence/state.py` + tests
- **Dependency:** Analysis (5) — needs sentiment events to subscribe to
- **Scope:** 1 conversation
- **Notes:** Wire to event bus. Integration test: sentiment event triggers influence recalculation.

### 7. API Layer (Level 8)
- **Files:** `api/schemas.py`, `api/websocket.py`, `api/routes.py`, `api/app.py` + tests
- **Dependency:** Influence (6) — needs all event types defined
- **Scope:** 1 conversation
- **Notes:** schemas.py and websocket.py can be parallelized (Pattern C). Routes depend on schemas.

### 8. Dashboard (Level 9)
- **Files:** `dashboard/index.html`, `style.css`, `app.js`, `charts.js`
- **Dependency:** API Layer (7) — needs WebSocket and REST endpoints defined
- **Scope:** 1 conversation
- **Notes:** Vanilla HTML/JS + Chart.js CDN. Static file serving config in FastAPI.

### 9. Persistence + Discord Source (Level 9)
- **Files:** `persistence/null.py`, `persistence/postgres.py`, `sources/discord.py` + tests
- **Dependency:** Protocols (2) for interfaces, API Layer (7) for full integration
- **Scope:** 1 conversation
- **Notes:** NullRepository and PostgresRepository can be parallelized. Discord source requires a test bot token for integration testing.

### 10. Integration & Polish (Level 10)
- **Files:** `__main__.py` full wiring, integration tests, load tests
- **Dependency:** All above
- **Scope:** 1 conversation
- **Notes:** End-to-end test with FileAudioSource. Load test with 5 concurrent speakers. Final CLAUDE.md update.

## Completed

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
