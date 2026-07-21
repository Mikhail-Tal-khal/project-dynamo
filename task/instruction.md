# Task: Distributed Multi-Worker Script Fix

## Objective

Diagnose and fix silent output-sharding corruption in a distributed multi-worker file-processing script.

## Overview

The processing script at `/app/train.py` reads sharded JSONL files from `/app/data/<DATA_CONFIG>/` and appends processed samples to `/app/outputs/<DATA_CONFIG>/processed_ids.jsonl`. It is invoked once per worker rank, with `RANK`, `WORLD_SIZE`, and `DATA_CONFIG` set externally.

The script includes a crash-simulation hook. When `SIMULATE_CRASH` is "1", the process terminates partway through at `CRASH_AT_SEQUENCE` (default: 5). Upon re-invocation, the worker must resume from the shared output directory, ensuring no data loss or corruption.

## Requirements

- **Exactly-Once Processing**: Every distinct sample must be processed and written exactly once.
- **Version Deduplication**: The final output must exclusively contain the highest `version` of any given `sample_id`. Do not assume the highest version appears in any predictable order.
- **Contiguous Sequences**: Each worker's `sequence` field must increase by exactly 1 per write, with no gaps, no resets, and no duplicates.
- **Distributed Utilization**: Genuinely utilize all `WORLD_SIZE` logical workers.
- **Determinism**: Running the same scenario twice from a clean output directory must produce identical results.

## Technical Constraints

- **Memory Efficiency**: Do not load entire shards into memory at once during the writing phase; process records incrementally.
- **Crash-Resilience**: If a process crashes mid-write, your recovery logic must ensure that no partial records (torn JSON) exist in the shared output file upon restart or when subsequent workers append data.
- **Direct Shared Writes**: You must not create any intermediate files, per-worker journals, SQLite databases, or separate log files. All workers must write directly to the single shared `OUTPUT_PATH` file concurrently.

## Output Format

Each output line must be a JSON object containing:
`sample_id`, `logical_rank`, `logical_worker`, `sequence`, `version`.
