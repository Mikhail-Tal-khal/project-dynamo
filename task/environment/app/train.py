import json
import os
import sys

DATA_CONFIG = os.environ.get("DATA_CONFIG", "cfg_a")
DATA_DIR = f"/app/data/{DATA_CONFIG}"
OUTPUT_DIR = f"/app/outputs/{DATA_CONFIG}"
OUTPUT_PATH = f"{OUTPUT_DIR}/processed_ids.jsonl"
CRASH_AT_SEQUENCE = int(os.environ.get("CRASH_AT_SEQUENCE", "5"))

class StateManager:
    """Manages rank-specific checkpointing."""
    def __init__(self, rank):
        self.checkpoint_file = f"{OUTPUT_DIR}/rank_{rank}_checkpoint.json"
    
    def save(self, sequence):
        with open(self.checkpoint_file, 'w') as f:
            json.dump({"sequence": sequence}, f)
            
    def load(self):
        if os.path.exists(self.checkpoint_file):
            with open(self.checkpoint_file, 'r') as f:
                return json.load(f).get("sequence", -1)
        return -1

def run_training():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    shard_files = sorted(os.listdir(DATA_DIR))
    shards_per_worker = len(shard_files) // world_size
    my_shards = shard_files[rank * shards_per_worker : (rank + 1) * shards_per_worker]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    state = StateManager(rank)
    global_sequence = state.load() + 1
    
    buffer = []
    
    for shard_name in my_shards:
        shard_path = os.path.join(DATA_DIR, shard_name)
        with open(shard_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                
                result = {
                    "sample_id": data['sample_id'],
                    "logical_rank": rank,
                    "logical_worker": rank,
                    "sequence": global_sequence,
                    "version": data.get("version", 1),
                }
                
                buffer.append(result)
                
                state.save(global_sequence)
                
                if os.environ.get("SIMULATE_CRASH") == "1" and global_sequence == CRASH_AT_SEQUENCE:
                    os._exit(1)

                if len(buffer) >= 4:
                    with open(OUTPUT_PATH, 'a') as out_f:
                        for item in buffer:
                            out_f.write(json.dumps(item) + "\n")
                    buffer.clear()
                    
                global_sequence += 1

    if buffer:
        with open(OUTPUT_PATH, 'a') as out_f:
            for item in buffer:
                out_f.write(json.dumps(item) + "\n")

if __name__ == "__main__":
    run_training()