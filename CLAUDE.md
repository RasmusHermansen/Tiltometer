# Tiltometer

Real-time audio sentiment and influence analysis system.

For the full architecture and design document, see [`plan/masterplan.md`](plan/masterplan.md).

## What this project does

Tiltometer captures live audio from group conversations, transcribes speech per-speaker, classifies fine-grained emotions (joy, fear, anger, hope, etc.), and computes influence scores showing who shifts the group's emotional state. Results are streamed to a live dashboard and REST API within 5 seconds of speech. The audio source is pluggable via a protocol-based abstraction; the two MVP sources are a Discord voice bot and a local microphone input.

## Architecture

The system is a single-process Python pipeline:

```
Audio Source → Processing (normalize + VAD) → Transcription (faster-whisper) → Sentiment (HuggingFace) → Event Bus → Dashboard/API/DB
```

See `plan/masterplan.md` for the full architecture document.

## Tech stack

- **Language:** Python 3.12+
- **Audio source:** Protocol-based; Discord via Pycord (py-cord), local microphone via sounddevice
- **STT:** faster-whisper (large-v3-turbo model, local GPU)
- **Sentiment:** HuggingFace transformers (SamLowe/roberta-base-go_emotions, CPU)
- **VAD:** Silero VAD for speech segmentation
- **API:** FastAPI + WebSocket
- **Dashboard:** Vanilla HTML/JS + Chart.js
- **Persistence:** PostgreSQL via asyncpg (optional, configurable)
- **Config:** Pydantic Settings

## Project structure

Source code lives in `src/tiltometer/`. Key modules:
- `sources/` — Audio source protocol + implementations (Discord, local microphone)
- `processing/` — Audio normalization + VAD chunking
- `transcription/` — STT engine abstraction + faster-whisper
- `analysis/` — Sentiment analyzer abstraction + HuggingFace
- `influence/` — Per-speaker influence scoring
- `api/` — FastAPI app, REST routes, WebSocket
- `persistence/` — Optional PostgreSQL storage
- `events.py` — Async event bus connecting components

## Design principles

- **Source-agnostic** — pluggable audio sources via protocol abstraction (Discord is the PoC, not the goal)
- **Protocol-based abstractions** at all swap points (audio source, STT engine, sentiment analyzer, persistence)
- **Self-hosted** — all ML runs locally, no cloud API dependencies
- **Real-time** — end-to-end <5 seconds from speech to dashboard update
- **Single session MVP** — one conversation at a time on one machine

## Current state

- **Phase:** Dashboard Refactoring Complete
- **Last conversation:** 2026-03-16 — Dashboard refactoring: bug fixes (WS JSON safety, fetch error handling, NaN guards), code quality (centralized logging, helper extraction, dead code removal), WebSocket robustness (heartbeat, timeout, bounded reconnect), accessibility (ARIA, focus trap, contrast, reduced-motion), CSS quality (.hidden class, specific transitions, XS breakpoint), theme unification (CSS custom properties for all colors). 5 commits, 405 tests, mypy strict, ruff clean.
- **Next priority:** Discord live testing, multi-session support, session export/import.
- **Tooling:** uv for environment management, ruff for formatting/linting (see Conventions)

## Conversation startup protocol

At the start of every conversation, before writing any code:

1. Read `plan/status.md` and `plan/backlog.md`
2. Run `git status`, `git log --oneline -10`, `git branch -a`
3. State explicitly: "This conversation implements [X]. Relevant masterplan sections: [N]. Dependencies [Y, Z] are complete."
4. Spawn a Reconnaissance Agent to read relevant masterplan sections + existing protocols/code
5. Only then begin implementation

## Conversation end protocol

Before concluding any conversation where code was written:

1. Run all applicable quality gates (mypy, ruff, pytest)
2. Update `plan/status.md` — mark completed files as `done`, in-progress as `in progress`
3. Update `plan/backlog.md` — move completed items to the "Completed" section with date
4. Commit all changes with a conventional commit message
5. State: "Completed: [X]. Next conversation should pick up: [Y]."

## Agent workflow patterns

Use these patterns proactively — do not wait to be asked:

- **A: Reconnaissance** — before starting any module, read masterplan + existing protocols
- **B: Architecture Validation** — after writing protocols, verify against masterplan
- **C: Parallel Implementation** — independent modules at same dependency level, disjoint file sets
- **D: Self-Review** — after completing any file, fresh-context review against spec
- **E: Cross-Module Consistency** — after completing a layer, check all imports/types/events
- **F: Test Verification** — after tests written, verify coverage and edge cases

## Quality gates

Run before any merge to main:

1. `mypy --strict` passes
2. `ruff check` + `ruff format --check` pass
3. `pytest -v --cov=tiltometer` (80% per module, 90% for protocol impls)
4. Cross-Module Consistency Agent (Pattern E)
5. Masterplan alignment check
6. CLAUDE.md and plan/status.md updated

## Conventions

- All protocols use `typing.Protocol` (not ABC) — see ADR-001
- All async code uses asyncio (no threading except `run_in_executor` for ML inference)
- Dataclasses for data, Pydantic for config/API schemas
- Imports: stdlib, then blank line, third-party, then blank line, local (isort profile=black)
- Type hints on all public functions
- Docstrings: Google style, on all public classes and functions
- Line length: 88 (black/ruff default)
- Commit messages: Conventional Commits (`feat(scope): description`)
- **Ruff:** When you are finished with implementation, run `uv run ruff format` and `uv run ruff check --fix` on all Python files you edited. Do NOT run ruff after every single edit — only once at the end.

## Active decisions

Key decisions affecting current work (full log in `plan/decisions.md`):

- **ADR-001:** `typing.Protocol` over ABC for all abstractions
- **ADR-002:** Single-process architecture with async event bus
- **ADR-003:** Whisper on GPU, GoEmotions on CPU (avoid contention)
- **ADR-007:** Protocol-first development — all interfaces before any implementation

## Known gotchas

(Populated as discovered during implementation)

## Running

```bash
python -m tiltometer
```

## Configuration

See `config.example.yaml`. Key settings are configurable via YAML or environment variables.

## Plan files

- `plan/masterplan.md` — Full architecture spec (immutable; amendments require ADR)
- `plan/status.md` — Per-file implementation status grid
- `plan/backlog.md` — Ordered work queue with dependencies
- `plan/decisions.md` — Append-only Architecture Decision Records
