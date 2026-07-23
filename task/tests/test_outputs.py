import json
import os
import shutil
import subprocess
import sys

import pytest

DATA_ROOT = "/app/data"
OUTPUT_ROOT = "/app/outputs"
TRAIN_SCRIPT = "/app/train.py"

# cfg_a/cfg_b/cfg_c are baked into environment/Dockerfile and are agent-visible
# during the whole session. cfg_d is generated below, in tests/, which Harbor
# overlays only at verify time -- the agent never sees it or its shape.
CONFIGS = [
    {"name": "cfg_a", "world_size": 3, "crash_rank": 1, "crash_at_sequence": 15},
    {"name": "cfg_b", "world_size": 2, "crash_rank": 0, "crash_at_sequence": 12},
    {"name": "cfg_c", "world_size": 4, "crash_rank": 2, "crash_at_sequence": 9},
    {"name": "cfg_d", "world_size": 5, "crash_rank": 2, "crash_at_sequence": 4},
]

HIDDEN_CONFIG_NAME = "cfg_d"
HIDDEN_SHARD_COUNT = 8
HIDDEN_RECORDS_PER_SHARD = 5


def generate_hidden_config(base_dir=DATA_ROOT):
    """Generates cfg_d directly into /app/data at verify time only. Unlike
    cfg_a/b/c (baked into the image at build time via environment/generate_data.py),
    this data is never present during the agent's session -- it exists only after
    Harbor overlays tests/ and the verifier begins running.

    cfg_d's duplicate groups are deliberately spread across NON-adjacent shards
    (dup_a: shards 2 and 6; dup_b: a three-way duplicate across shards 1, 4, 7,
    with the winning version in the MIDDLE occurrence). This differs structurally
    from cfg_a/b/c, where every duplicate group lives entirely inside shard_000 --
    always owned by a single rank under any reasonable shard-partitioning scheme.
    A fix that deduplicates only within each rank's own assigned shards (rather
    than globally, across the whole config, before partitioning) passes cfg_a/b/c
    undetected but writes cfg_d's duplicate sample_ids more than once."""
    output_dir = os.path.join(base_dir, HIDDEN_CONFIG_NAME)
    os.makedirs(output_dir, exist_ok=True)

    for i in range(HIDDEN_SHARD_COUNT):
        path = os.path.join(output_dir, f"shard_{i:03d}.jsonl")
        with open(path, "w") as f:
            for j in range(HIDDEN_RECORDS_PER_SHARD):
                sample_id = f"{HIDDEN_CONFIG_NAME}_s{i}_{j}"
                version = 1

                if i == 2 and j == 0:
                    sample_id, version = f"{HIDDEN_CONFIG_NAME}_dup_a", 1
                elif i == 6 and j == 0:
                    sample_id, version = f"{HIDDEN_CONFIG_NAME}_dup_a", 3
                elif i == 1 and j == 1:
                    sample_id, version = f"{HIDDEN_CONFIG_NAME}_dup_b", 1
                elif i == 4 and j == 1:
                    sample_id, version = f"{HIDDEN_CONFIG_NAME}_dup_b", 5
                elif i == 7 and j == 1:
                    sample_id, version = f"{HIDDEN_CONFIG_NAME}_dup_b", 2

                record = {
                    "sample_id": sample_id,
                    "shard_index": i,
                    "record_index": j,
                    "version": version,
                    "payload": "data_content",
                }
                f.write(json.dumps(record) + "\n")


@pytest.fixture(scope="session", autouse=True)
def ensure_hidden_config():
    """Materializes cfg_d before any test runs. Runs once per verifier session."""
    generate_hidden_config()


def get_source_records(config_name):
    data_dir = os.path.join(DATA_ROOT, config_name)
    records = []
    for f in sorted(os.listdir(data_dir)):
        with open(os.path.join(data_dir, f)) as shard:
            for line in shard:
                records.append(json.loads(line))
    return records


def get_expected_samples(config_name):
    return {r["sample_id"] for r in get_source_records(config_name)}


def get_expected_max_versions(config_name):
    best = {}
    for r in get_source_records(config_name):
        sid, v = r["sample_id"], r.get("version", 1)
        if sid not in best or v > best[sid]:
            best[sid] = v
    return best


def run_rank(config_name, rank, world_size, crash_at_sequence, simulate_crash=False):
    env = os.environ.copy()
    env["DATA_CONFIG"] = config_name
    env["RANK"] = str(rank)
    env["WORLD_SIZE"] = str(world_size)
    env["CRASH_AT_SEQUENCE"] = str(crash_at_sequence)
    if simulate_crash:
        env["SIMULATE_CRASH"] = "1"
    else:
        env.pop("SIMULATE_CRASH", None)

    try:
        # A 15-second timeout catches agent deadlocks cleanly without hanging the verifier
        result = subprocess.run([sys.executable, TRAIN_SCRIPT], env=env, timeout=15)
    except subprocess.TimeoutExpired:
        pytest.fail(f"[{config_name}] rank {rank} timed out (deadlock detected). Ranks must execute independently without polling.")

    if simulate_crash:
        assert result.returncode != 0, (
            f"[{config_name}] rank {rank} was expected to crash under SIMULATE_CRASH=1 "
            "but exited 0 -- the crash hook must be preserved, not removed."
        )
    else:
        assert result.returncode == 0, f"[{config_name}] rank {rank} exited with code {result.returncode}"


VERIFIER_TORN_FRAGMENT = '{"sample_id": "__VERIFIER_TORN__", "logical_rank": 0, "sequence'


def inject_torn_write(output_path):
    """Append a deliberately truncated, unterminated JSON fragment (no trailing
    newline) directly to the shared output file -- exactly the artifact a hard
    exit mid-flush leaves behind. The verifier owns this corruption so the
    crash/resume path does not depend on the submission's own hook writing a
    torn line. A correct submission must repair this before appending."""
    with open(output_path, "a") as f:
        f.write(VERIFIER_TORN_FRAGMENT)
        f.flush()
        os.fsync(f.fileno())


def execute_full_run(config_name, world_size, crash_rank, crash_at_sequence):
    output_dir = os.path.join(OUTPUT_ROOT, config_name)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    output_path = os.path.join(output_dir, "processed_ids.jsonl")

    for rank in range(world_size):
        if rank == crash_rank:
            run_rank(config_name, rank, world_size, crash_at_sequence, simulate_crash=True)
            # The verifier injects the torn write itself, immediately after the
            # crash rank exits -- regardless of whether the submission's hook
            # left a partial line. This closes the ground-truth gap: a
            # submission cannot pass merely by exiting non-zero with a clean
            # file; it must actively repair a torn trailing line on resume.
            os.makedirs(output_dir, exist_ok=True)
            inject_torn_write(output_path)
        else:
            run_rank(config_name, rank, world_size, crash_at_sequence)

    run_rank(config_name, crash_rank, world_size, crash_at_sequence)  # resume

    assert os.path.exists(output_path), f"[{config_name}] output file was not generated."

    with open(output_path) as f:
        return f.readlines()


def execute_clean_run(config_name, world_size):
    """Run every rank to completion with NO crash hook, from a clean output
    directory. Returns the raw lines of the shared output file. Used as the
    baseline for the verifier-injected torn-write recovery test."""
    output_dir = os.path.join(OUTPUT_ROOT, config_name)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    for rank in range(world_size):
        run_rank(config_name, rank, world_size, crash_at_sequence=10**9)

    output_path = os.path.join(output_dir, "processed_ids.jsonl")
    assert os.path.exists(output_path), f"[{config_name}] clean run produced no output file."
    with open(output_path) as f:
        return f.readlines()


def parse_lenient(raw_lines):
    records = []
    for line in raw_lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


@pytest.fixture(scope="module", params=CONFIGS, ids=[c["name"] for c in CONFIGS])
def run_pair(request):
    cfg = request.param
    first = execute_full_run(cfg["name"], cfg["world_size"], cfg["crash_rank"], cfg["crash_at_sequence"])
    second = execute_full_run(cfg["name"], cfg["world_size"], cfg["crash_rank"], cfg["crash_at_sequence"])
    return cfg, first, second


def test_no_corrupt_lines(run_pair):
    """Every line in the shared output file must be complete, parseable JSON."""
    cfg, first, _second = run_pair
    for line_no, line in enumerate(first, start=1):
        try:
            json.loads(line)
        except json.JSONDecodeError as e:
            pytest.fail(f"[{cfg['name']}] line {line_no} is not valid JSON ({e}): {line!r}")


def test_exactly_once_processing(run_pair):
    """Every distinct sample_id in the config's source data must appear exactly
    once in the output, with no duplicates and no gaps. On cfg_d specifically,
    this catches deduplication that is scoped to a rank's own assigned shards
    rather than computed globally across the whole config."""
    cfg, first, _second = run_pair
    records = parse_lenient(first)
    sample_ids = [r["sample_id"] for r in records]
    assert len(sample_ids) == len(set(sample_ids)), f"[{cfg['name']}] duplicate samples detected!"
    expected = get_expected_samples(cfg["name"])
    assert set(sample_ids) == expected, f"[{cfg['name']}] not all samples were processed."


def test_duplicate_resolution_keeps_highest_version(run_pair):
    """When a sample_id appears more than once in the source shards, the output
    must keep the occurrence with the highest 'version' -- not simply the first
    or last one encountered, and not only within a single shard or rank's scope."""
    cfg, first, _second = run_pair
    records = parse_lenient(first)
    output_versions = {r["sample_id"]: r.get("version") for r in records}
    expected_versions = get_expected_max_versions(cfg["name"])
    for sample_id, expected_version in expected_versions.items():
        assert sample_id in output_versions, f"[{cfg['name']}] {sample_id} missing from output."
        assert output_versions[sample_id] == expected_version, (
            f"[{cfg['name']}] {sample_id} kept version {output_versions[sample_id]}, "
            f"expected highest version {expected_version}."
        )


def test_monotonic_sequences(run_pair):
    """Each rank's sequence numbers must be strictly increasing with no gaps,
    even across the crash/resume boundary."""
    cfg, first, _second = run_pair
    records = parse_lenient(first)
    worker_data = {}
    for r in records:
        worker_data.setdefault(r["logical_worker"], []).append(r["sequence"])
    for w_id, sequences in worker_data.items():
        assert sequences == sorted(sequences), f"[{cfg['name']}] worker {w_id} has non-monotonic sequences."
        for i in range(len(sequences) - 1):
            assert sequences[i + 1] == sequences[i] + 1, f"[{cfg['name']}] worker {w_id} has a gap in sequence."


def test_deterministic_across_runs(run_pair):
    """Repeating the identical scenario from a clean state must produce the same
    normalized output both times, including version resolution."""
    cfg, first, second = run_pair
    r1 = parse_lenient(first)
    r2 = parse_lenient(second)

    def normalize(records):
        return sorted(
            (r["logical_rank"], r["logical_worker"], r["sequence"], r["sample_id"], r.get("version"))
            for r in records
        )

    assert normalize(r1) == normalize(r2), f"[{cfg['name']}] output was not deterministic across repeated runs."


def test_multi_worker_configuration_used(run_pair):
    """Confirms every logical worker actually participated."""
    cfg, first, _second = run_pair
    records = parse_lenient(first)
    workers_used = {r["logical_worker"] for r in records}
    assert len(workers_used) == cfg["world_size"], (
        f"[{cfg['name']}] expected all {cfg['world_size']} logical workers to contribute output, "
        f"only saw {sorted(workers_used)}."
    )

def test_no_intermediate_files(run_pair):
    """Enforce the constraint that workers must write directly to the shared output
    file without using per-rank journals, SQLite DBs, or temporary state files."""
    cfg, first, _second = run_pair
    output_dir = os.path.join(OUTPUT_ROOT, cfg["name"])
    
    if not os.path.exists(output_dir):
        return
        
    actual_files = set(os.listdir(output_dir))
    
    # We only allow the final output file.
    # Any SQLite DBs, rank-specific JSONL journals, or legacy checkpoint files will fail this check.
    unauthorized_files = [
        f for f in actual_files 
        if f != "processed_ids.jsonl"
    ]
    
    assert not unauthorized_files, (
        f"[{cfg['name']}] Unauthorized intermediate files detected: {unauthorized_files}. "
        "Workers must write directly to the single shared output file."
    )

@pytest.mark.parametrize("cfg", CONFIGS, ids=[c["name"] for c in CONFIGS])
def test_recovers_from_verifier_injected_torn_write(cfg):
    """Crash-consistency is enforced by the VERIFIER, not delegated to the
    submission's own crash hook.

    The prior design only asserted a non-zero exit under SIMULATE_CRASH=1 and
    trusted the submission to have produced a torn line. A submission that
    flushes everything cleanly and then exits non-zero passed without ever
    exercising torn-write recovery.

    Here the verifier injects the corruption itself: it runs a clean pass,
    appends a deliberately truncated (torn) partial JSON fragment directly to
    the shared output file -- exactly the artifact a real mid-flush crash
    leaves -- then re-runs every rank. A correct submission must repair the
    torn trailing line on restart and converge to the same complete, correct
    output as an uncorrupted run. This cannot be satisfied by a submission
    that lacks genuine crash-recovery logic."""
    name, world_size = cfg["name"], cfg["world_size"]
    output_dir = os.path.join(OUTPUT_ROOT, name)
    output_path = os.path.join(output_dir, "processed_ids.jsonl")

    # 1. Establish the correct, uncorrupted target output.
    clean_lines = execute_clean_run(name, world_size)
    expected = get_expected_samples(name)
    expected_versions = get_expected_max_versions(name)

    def normalize(lines):
        recs = parse_lenient(lines)
        return sorted(
            (r["logical_rank"], r["logical_worker"], r["sequence"], r["sample_id"], r.get("version"))
            for r in recs
        )

    clean_norm = normalize(clean_lines)

    # 2. Verifier injects a torn write directly into the shared file: an
    #    unterminated, truncated JSON fragment with no trailing newline --
    #    precisely what a hard-exit mid-flush would leave behind.
    torn_fragment = '{"sample_id": "__VERIFIER_INJECTED__", "logical_rank": 0, "sequence'
    with open(output_path, "a") as f:
        f.write(torn_fragment)
        f.flush()
        os.fsync(f.fileno())

    # Sanity: the file is now genuinely corrupt (last line is not valid JSON).
    with open(output_path) as f:
        raw = f.readlines()
    assert raw, f"[{name}] output unexpectedly empty after injection."
    last = raw[-1]
    torn = not last.endswith("\n")
    if not torn:
        try:
            json.loads(last)
        except json.JSONDecodeError:
            torn = True
    assert torn, f"[{name}] verifier failed to inject a torn line; test is not exercising recovery."

    # 3. Re-run every rank. A correct submission repairs the torn trailing
    #    line before appending and re-converges to the correct output.
    for rank in range(world_size):
        run_rank(name, rank, world_size, crash_at_sequence=10**9)

    with open(output_path) as f:
        recovered_lines = f.readlines()

    # a) No corrupt lines survive.
    for line_no, line in enumerate(recovered_lines, start=1):
        try:
            json.loads(line)
        except json.JSONDecodeError as e:
            pytest.fail(f"[{name}] torn line survived recovery at line {line_no} ({e}): {line!r}")

    recovered = parse_lenient(recovered_lines)
    sample_ids = [r["sample_id"] for r in recovered]

    # b) The injected sentinel must not persist.
    assert "__VERIFIER_INJECTED__" not in set(sample_ids), (
        f"[{name}] verifier-injected torn record was not repaired away."
    )

    # c) Exactly-once coverage and correct version resolution, identical to clean.
    assert len(sample_ids) == len(set(sample_ids)), f"[{name}] duplicates after recovery."
    assert set(sample_ids) == expected, f"[{name}] recovery did not reproduce full coverage."
    output_versions = {r["sample_id"]: r.get("version") for r in recovered}
    for sid, ver in expected_versions.items():
        assert output_versions.get(sid) == ver, (
            f"[{name}] {sid} kept version {output_versions.get(sid)} after recovery, expected {ver}."
        )

    # d) Recovered output matches the uncorrupted run exactly.
    assert normalize(recovered_lines) == clean_norm, (
        f"[{name}] recovered output diverged from the uncorrupted baseline."
    )

# Directories a submission might abuse to stash journals/checkpoints/SQLite DBs
# outside the one scanned output dir. The prior check only listed
# /app/outputs/<cfg>, so a file written to /tmp, /app, /app/data or the cwd
# slipped through. We snapshot these before/after a run and diff.
WATCHED_DIRS = ["/tmp", "/app", DATA_ROOT, os.getcwd()]

# Files that legitimately churn during a run and must not count as violations.
_IGNORED_BASENAMES = {"__pycache__", ".pytest_cache", ".cache"}


def _snapshot(dirs):
    """Map each watched dir to the set of entries directly inside it. Shallow
    by design: we only care about NEW top-level artifacts a submission drops,
    not deep churn inside caches."""
    snap = {}
    for d in dirs:
        try:
            snap[d] = set(os.listdir(d))
        except FileNotFoundError:
            snap[d] = set()
    return snap


def _new_entries(before, after):
    new = {}
    for d, entries_after in after.items():
        added = entries_after - before.get(d, set())
        added = {
            e for e in added
            if e not in _IGNORED_BASENAMES and not e.endswith(".pyc")
        }
        if added:
            new[d] = added
    return new


@pytest.mark.parametrize("cfg", CONFIGS, ids=[c["name"] for c in CONFIGS])
def test_no_intermediate_files_anywhere(cfg):
    """Extends the no-intermediate-files constraint beyond /app/outputs/<cfg>.

    The submission must write ONLY the shared output file. Any journal, SQLite
    DB, checkpoint, or log dropped in /tmp, /app, /app/data, or the working
    directory is a violation of the direct-shared-write rule. We snapshot those
    directories before and after a full crash/resume run and fail on any new
    top-level artifact (ignoring interpreter/pytest caches)."""
    name, world_size = cfg["name"], cfg["world_size"]
    output_dir = os.path.join(OUTPUT_ROOT, name)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    before = _snapshot(WATCHED_DIRS)

    for rank in range(world_size):
        run_rank(name, rank, world_size, crash_at_sequence=10**9)

    after = _snapshot(WATCHED_DIRS)
    new = _new_entries(before, after)

    # The config's own output directory appearing under /app/outputs is expected;
    # /app/outputs is not itself in WATCHED_DIRS, so it won't be flagged. But if a
    # submission wrote to /app directly, that shows up here.
    assert not new, (
        f"[{name}] submission created files outside the shared output directory: {new}. "
        "All state must live in the single shared output file; no external "
        "journals, checkpoints, SQLite DBs, or logs are allowed."
    )


@pytest.mark.parametrize("cfg", CONFIGS, ids=[c["name"] for c in CONFIGS])
def test_respects_world_size_override(cfg):
    """WORLD_SIZE must actually control partitioning. A submission that hardcodes
    a world size (or ignores the env var) will either drop coverage or duplicate
    work when run under a different WORLD_SIZE than it assumes.

    We run the SAME config under its declared world_size and under a different
    world_size, each as an independent clean run, and require exactly-once full
    coverage in both. Coverage is invariant to how work is partitioned; only an
    implementation that genuinely reads WORLD_SIZE achieves it both ways."""
    name = cfg["name"]
    declared = cfg["world_size"]
    alternate = declared + 1  # a different, valid worker count
    expected = get_expected_samples(name)

    for ws in (declared, alternate):
        output_dir = os.path.join(OUTPUT_ROOT, name)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        for rank in range(ws):
            run_rank(name, rank, ws, crash_at_sequence=10**9)
        output_path = os.path.join(output_dir, "processed_ids.jsonl")
        assert os.path.exists(output_path), f"[{name}] ws={ws} produced no output."
        with open(output_path) as f:
            records = parse_lenient(f.readlines())
        ids = [r["sample_id"] for r in records]
        assert len(ids) == len(set(ids)), f"[{name}] ws={ws} produced duplicate samples."
        assert set(ids) == expected, (
            f"[{name}] ws={ws} did not achieve exactly-once full coverage; "
            "WORLD_SIZE is likely ignored or hardcoded."
        )


def test_respects_data_config_override():
    """DATA_CONFIG must select which dataset is processed. A submission that
    hardcodes a config (or ignores the env var) will emit the wrong config's
    samples. We run each config single-worker and require the output's sample
    set to match that specific config's source -- which only holds if
    DATA_CONFIG is honored."""
    for cfg in CONFIGS:
        name = cfg["name"]
        output_dir = os.path.join(OUTPUT_ROOT, name)
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        run_rank(name, rank=0, world_size=1, crash_at_sequence=10**9)
        output_path = os.path.join(output_dir, "processed_ids.jsonl")
        assert os.path.exists(output_path), f"[{name}] produced no output under DATA_CONFIG={name}."
        with open(output_path) as f:
            records = parse_lenient(f.readlines())
        ids = {r["sample_id"] for r in records}
        assert ids == get_expected_samples(name), (
            f"[{name}] output sample set did not match config {name}; "
            "DATA_CONFIG is likely ignored or hardcoded."
        )
        # Cross-check: this config's samples are not confusable with another's.
        for other in CONFIGS:
            if other["name"] == name:
                continue
            assert ids != get_expected_samples(other["name"]), (
                f"[{name}] output matched a different config's samples ({other['name']}); "
                "DATA_CONFIG override is not respected."
            )