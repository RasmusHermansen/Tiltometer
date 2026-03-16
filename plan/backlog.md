# Backlog (ordered by priority)

Last updated: 2026-03-16

## Next Up

- Discord live testing
- Multi-session support
- Session export/import

## Completed

### Dashboard Refactoring — 2026-03-16
- Bug fixes: WebSocket JSON.parse try-catch + shape validation, non-JSON error response handling, safeInt/safeFloat helpers, detached DOM element guard
- Code quality: removed dead code in charts.js, extracted createEmptyState/collectExistingElements/removeStaleElements helpers, centralized tiltLog logging
- WebSocket robustness: client-side heartbeat (30s ping, 45s timeout), 10s connection timeout, bounded reconnect (50 attempts max) with click-to-retry
- Accessibility: ARIA live regions, aria-hidden on decorative SVGs, aria-modal, role/aria-label on JS-generated elements, valence direction indicators, modal focus trap + focus restoration
- CSS quality: .hidden utility class replacing inline display:none, specific transition properties, WCAG AA contrast fix, body line-height 1.5, XS breakpoint (576px), stronger reduced-motion
- Theme unification: CSS custom properties for all canvas/chart colors, themeColor()/themeColorAlpha() JS utility, single source of truth in style.css
- 5 commits, 405 tests, mypy strict, ruff clean

### SER Dashboard Integration — 2026-03-15
- Added SER fields (`ser_enabled`, `ser_model_name`, `ser_device`, `ser_fusion_alpha`) to `PipelineConfigResponse` and `PipelineConfigUpdate`
- Added `ser_models` list to `ModelsInfo` and `/api/models` endpoint
- Dashboard: new SER section in pipeline modal with toggle, model select, device select, and fusion alpha slider
- Dashboard: model badge ("Text" / "Fused") on speaker rows showing analysis mode
- Header summary shows "SER" indicator when enabled
- CSS: SER section accent, range slider, model badge styles, detail row toggle
- 3 new tests (SER models endpoint, config defaults, config round-trip), 405 total passing, mypy strict, ruff clean

### Dashboard Whisper Tuning + Language Filter — 2026-03-15
- Deleted stale `config.yaml` (overrode defaults with wrong values, lacked new fields)
- Added 5 whisper tuning fields to API schemas (`PipelineConfigResponse`/`PipelineConfigUpdate`) and `get_config()`
- Dashboard control panel: language input, beam size, initial prompt, condition-on-previous checkbox, word timestamps checkbox, repetition penalty
- Language validation filter in `faster_whisper.py`: forced language mismatch → empty, auto-detect low confidence (<0.5) → empty
- 4 new tests (language match/mismatch, auto-detect high/low confidence), 402 total passing, mypy strict, ruff clean

### Speech Emotion Recognition (SER) + Text/Audio Fusion — 2026-03-15
- `AudioEmotionAnalyzer` protocol + `AudioEmotionResult`/`AudioEmotionScore` data types (ADR-001 Protocol pattern)
- `Wav2Vec2EmotionAnalyzer` — wav2vec2-XLSR SER model via HuggingFace `audio-classification` pipeline, CPU inference via `run_in_executor`
- SER emotion mapping: 8 wav2vec2 labels (angry/calm/disgust/fearful/happy/neutral/sad/surprised) → 8 target emotions
- `FusedAnalyzer` — concurrent `asyncio.gather` of text + audio analysis, configurable alpha blending, recomputed valence/arousal
- Audio passthrough: `TranscriptionWorker` callback now receives raw audio alongside transcription result
- Pipeline manager: conditional SER initialization when `ser_enabled=true`, fused analysis routing, SER shutdown/cleanup
- Config: `ser_enabled`, `ser_model_name`, `ser_device`, `ser_fusion_alpha` fields + `config.example.yaml` updated
- 43 new tests (7 protocol, 11 mapping, 7 wav2vec2, 14 fused, 3 pipeline manager SER), 397 total passing, mypy strict, ruff clean


### Pipeline Health Monitoring + Session/Pipeline Unification — 2026-03-15
- `_run_pipeline` re-raises exceptions instead of swallowing them
- Pipeline task done-callback (`_on_pipeline_task_done`) detects failure/completion
- `_handle_pipeline_failure` transitions to ERROR state, cleans up components
- `_handle_pipeline_completed` transitions to IDLE via orderly shutdown (e.g. file source exhausted)
- Race protection: handlers guard with `async with self._lock` + state checks
- Session stop (`/api/session/stop`) delegates to `pipeline_manager.stop()` when pipeline running
- Session start (`/api/session/start`) delegates to `pipeline_manager.start()` when pipeline idle
- `create_router` and `create_app` pass `pipeline_manager` through to route handlers
- 17 new tests (12 pipeline_manager, 4 routes, 1 ruff fix), 355 total passing, mypy strict, ruff clean

### Dashboard Pipeline Control Panel — 2026-03-14
- `PipelineManager` state machine (IDLE→STARTING→RUNNING→STOPPING→ERROR) with asyncio.Lock
- `PIPELINE_STATE_CHANGED` event for real-time state updates to dashboard
- Control API: GET /api/devices, /api/models, /api/pipeline/{state,config}, PUT config, POST start/stop
- 5 new Pydantic schemas (DeviceInfo, ModelsInfo, PipelineStateResponse, PipelineConfigResponse, PipelineConfigUpdate)
- WebSocket broadcasts `pipeline_state` messages
- `__main__.py` refactored: server starts alone, pipeline started from UI or --autostart flag
- `config.py`: added `autostart` field
- Dashboard control panel: audio source, microphone device, Whisper model/device/compute, sentiment model selects
- Control panel collapses to compact bar when running, expands when idle
- Pipeline lifecycle logic extracted from `__main__.py` into `PipelineManager`
- 30 new tests (15 pipeline_manager, 15 control API), 338 total passing, mypy strict, ruff clean

### Session Start/Stop Controls — 2026-03-14
- `InfluenceEngine.reset()` clears speaker state and group history for new sessions
- `SessionState.reset()` clears all session data for fresh start
- `SessionControlResponse` schema for start/stop action responses
- `POST /api/session/start` — creates new session, resets state, 409 if already active
- `POST /api/session/stop` — ends current session, 409 if no active session
- WebSocket broadcasts `session_started` and `session_stopped` events
- `create_app` accepts external `SessionState` and `InfluenceEngine`
- `__main__.py` externalizes SessionState, gates `on_transcription` by `is_active`, fixes shutdown
- Dashboard: Stop/Start session buttons in header, `resetCharts()`, `resetAudioStream()`, session WS handlers
- 16 new tests (6 routes, 3 engine, 3 app, 2 websocket, 2 integration fixes), 308 total passing, mypy strict, ruff clean

### Session Functionality — 2026-03-14
- Protocol extension: 6 new methods on SessionRepository (create_session, end_session, get_session, list_sessions, get_session_sentiment, get_session_influence), session_id keyword on store_sentiment/store_influence
- PostgreSQL: sessions table, session_id column on sentiment_events/influence_snapshots, 6 new query implementations
- Aggregation engine: 4 pure functions (word frequency, emotion distribution, speaker stats, influence summary) + stop words
- Pipeline: session_id threaded through sentiment payloads, influence payloads, persistence callbacks, lifecycle calls
- API: 3 new endpoints (GET /api/sessions, /api/sessions/{id}, /api/sessions/{id}/aggregations), 6 new Pydantic schemas
- Dashboard: Live/Sessions tab navigation, session history browser, aggregation visualizations (word freq bar chart, emotion doughnut, speaker/influence tables)
- NullRepository: all new methods as no-ops
- 130 tests in modified modules (23 new aggregation tests, 12 new postgres tests, 8 new null tests, 10 new API tests, 7 new schema tests), mypy strict, ruff clean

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
