# Architecture Decisions

Append-only log. Never delete an entry — add a superseding entry if a decision changes.

---

## ADR-001: Protocol-based abstractions over ABC (2026-03-14)

**Context:** Need swap points for audio sources, STT engines, sentiment analyzers, persistence, and influence dimensions.

**Decision:** Use `typing.Protocol` (structural subtyping) rather than `abc.ABC`.

**Rationale:** Protocols don't require inheritance, enable easier testing with ad-hoc mock objects, and are more Pythonic for duck typing. Any object that satisfies the method signatures is a valid implementation without needing to inherit from a base class.

**Status:** Active

---

## ADR-002: Single-process architecture (2026-03-14)

**Context:** Could separate audio capture, transcription, and analysis into microservices or separate processes.

**Decision:** Single-process Python application with async event bus for internal communication.

**Rationale:** MVP simplicity. No inter-process serialization overhead. The latency budget is tight (<5s end-to-end) and IPC would add unnecessary latency. GPU inference runs in a thread pool executor within the same process.

**Status:** Active

---

## ADR-003: Whisper on GPU, GoEmotions on CPU (2026-03-14)

**Context:** Both ML models need compute. Running both on GPU could cause contention and OOM.

**Decision:** faster-whisper runs on GPU (primary latency bottleneck). GoEmotions sentiment model runs on CPU (15-50ms inference, not worth GPU contention).

**Rationale:** Whisper inference is the bottleneck (200-400ms per chunk on GPU). Sentiment inference is fast enough on CPU that GPU acceleration provides negligible benefit while risking VRAM pressure and scheduling contention with Whisper.

**Status:** Active

---

## ADR-004: Event bus pattern for pipeline decoupling (2026-03-14)

**Context:** Analysis results need to reach multiple consumers: WebSocket, REST API cache, influence engine, persistence layer.

**Decision:** Simple async callback-based pub/sub event bus (~30 lines). Named event types: `sentiment.analyzed`, `influence.updated`, `session.started`, `session.stopped`.

**Rationale:** Avoids tight coupling between analysis pipeline and delivery layer. Consumers can be added/removed without modifying the pipeline. Simple enough that a full message broker (Redis, RabbitMQ) is unnecessary for single-process architecture.

**Status:** Active

---

## ADR-005: Pycord for Discord voice receive (2026-03-14)

**Context:** Need a Discord library that supports receiving per-user audio from voice channels (not just playing audio).

**Decision:** `py-cord[voice]>=2.7.1` with custom `Sink` subclass.

**Rationale:** Pycord has built-in voice receive support with per-user audio routing via SSRC. The `Sink` API allows overriding `write(data, user)` to capture each 20ms Opus frame per speaker. discord.py does not natively support voice receive.

**Status:** Active

---

## ADR-006: janus for thread-to-async bridging (2026-03-14)

**Context:** Pycord's `Sink.write()` is called from an Opus decoder thread, but the rest of the pipeline is async.

**Decision:** Use `janus.Queue` to bridge sync writes from the Opus thread to async consumers.

**Rationale:** janus provides a single queue object with both `.sync_q` (thread-safe) and `.async_q` (asyncio-compatible) interfaces. This avoids manual lock management and integrates naturally with both the threading and asyncio worlds.

**Status:** Active

---

## ADR-007: Protocol-first development order (2026-03-14)

**Context:** Need to decide implementation ordering for a 10-module system.

**Decision:** Implement all protocol/interface files first (Level 1), before any concrete implementations. Follow the dependency graph strictly: foundation -> protocols -> implementations in pipeline order.

**Rationale:** Protocols are the architectural skeleton. Getting all interfaces right first means every implementation conversation has concrete, stable interfaces to code against. The Architecture Validation Agent (Pattern B) can verify each implementation against its protocol. This prevents the most common form of drift: interface mismatches between modules.

**Status:** Active
