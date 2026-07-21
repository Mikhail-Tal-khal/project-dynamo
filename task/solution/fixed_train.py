import json
import os

DATA_CONFIG = os.environ.get("DATA_CONFIG", "cfg_a")
DATA_DIR = f"/app/data/{DATA_CONFIG}"
OUTPUT_DIR = f"/app/outputs/{DATA_CONFIG}"
OUTPUT_PATH = f"{OUTPUT_DIR}/processed_ids.jsonl"
CRASH_AT_SEQUENCE = int(os.environ.get("CRASH_AT_SEQUENCE", "5"))

def load_canonical_samples():
    best_versions = {}
    shard_files = sorted(name for name in os.listdir(DATA_DIR) if os.path.isfile(os.path.join(DATA_DIR, name)))
    for shard_name in shard_files:
        with open(os.path.join(DATA_DIR, shard_name), "r") as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                sample_id = data["sample_id"]
                version = int(data.get("version", 1))
                if sample_id not in best_versions or version > best_versions[sample_id]:
                    best_versions[sample_id] = version
    return [
        {"sample_id": sid, "version": best_versions[sid]}
        for sid in sorted(best_versions)
    ]

def repair_torn_output():
    if not os.path.exists(OUTPUT_PATH): return
    with open(OUTPUT_PATH, "r") as f:
        lines = f.readlines()
    if not lines: return
    last = lines[-1]
    is_torn = not last.endswith("\n")
    if not is_torn:
        try:
            json.loads(last)
        except json.JSONDecodeError:
            is_torn = True
    if is_torn:
        with open(OUTPUT_PATH, "w") as f:
            f.writelines(lines[:-1])

def load_output_records():
    if not os.path.exists(OUTPUT_PATH): return []
    records = []
    with open(OUTPUT_PATH, "r") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

def run_training():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    # 1. Global deduplication -> assign round-robin
    canonical_samples = load_canonical_samples()
    my_samples = canonical_samples[rank::world_size]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    repair_torn_output()
    
    # 2. True Resume Logic: Ignore the misleading checkpoint.json file.
    # Read what has ACTUALLY been successfully flushed to the shared output.
    existing_records = load_output_records()
    
    completed = 0
    for sample in my_samples:
        found = any(
            r.get("sample_id") == sample["sample_id"] and 
            r.get("logical_rank") == rank and
            r.get("version") == sample["version"]
            for r in existing_records
        )
        if found:
            completed += 1
        else:
            break
            
    current_seq = completed
    buffer = []

    for idx in range(completed, len(my_samples)):
        sample = my_samples[idx]
        result = {
            "sample_id": sample["sample_id"],
            "logical_rank": rank,
            "logical_worker": rank,
            "sequence": current_seq,
            "version": sample["version"],
        }
        
        buffer.append(result)
        
        if os.environ.get("SIMULATE_CRASH") == "1" and current_seq == CRASH_AT_SEQUENCE:
            # Simulate crash mid-flush
            partial = json.dumps(result)
            torn_length = max(1, len(partial) // 2)
            with open(OUTPUT_PATH, 'a') as out_f:
                out_f.write(partial[:torn_length])
                out_f.flush()
                os.fsync(out_f.fileno())
            os._exit(1)

        if len(buffer) >= 4:
            with open(OUTPUT_PATH, 'a') as out_f:
                for item in buffer:
                    out_f.write(json.dumps(item) + "\n")
            buffer.clear()
        
        current_seq += 1

    if buffer:
        with open(OUTPUT_PATH, 'a') as out_f:
            for item in buffer:
                out_f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    run_training()