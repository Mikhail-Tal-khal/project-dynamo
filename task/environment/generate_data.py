import json
import os

CONFIGS = [
    {"name": "cfg_a", "shard_count": 7, "records_per_shard": 10},
    {"name": "cfg_b", "shard_count": 5, "records_per_shard": 8},
    {"name": "cfg_c", "shard_count": 9, "records_per_shard": 6},
]


def generate_synthetic_data(base_dir='/app/data'):
    for cfg in CONFIGS:
        output_dir = os.path.join(base_dir, cfg["name"])
        os.makedirs(output_dir, exist_ok=True)
        for i in range(cfg["shard_count"]):
            shard_filename = f"shard_{i:03d}.jsonl"
            file_path = os.path.join(output_dir, shard_filename)
            with open(file_path, 'w') as f:
                for j in range(cfg["records_per_shard"]):
                    sample_id = f"{cfg['name']}_s{i}_{j}"
                    version = 1

                    # shard_000 of every config carries two re-upload/correction
                    # groups. Group "dup_a": higher version is the FIRST line.
                    # Group "dup_b": higher version is the LAST line. Neither
                    # "keep first occurrence" nor "keep last occurrence" resolves
                    # both correctly -- only comparing the version field does.
                    if i == 0 and j == 0:
                        sample_id, version = f"{cfg['name']}_dup_a", 2
                    elif i == 0 and j == 1:
                        sample_id, version = f"{cfg['name']}_dup_a", 1
                    elif i == 0 and j == 2:
                        sample_id, version = f"{cfg['name']}_dup_b", 1
                    elif i == 0 and j == 3:
                        sample_id, version = f"{cfg['name']}_dup_b", 2

                    record = {
                        "sample_id": sample_id,
                        "shard_index": i,
                        "record_index": j,
                        "version": version,
                        "payload": "data_content",
                    }
                    f.write(json.dumps(record) + "\n")
        print(f"[{cfg['name']}] generated {cfg['shard_count']} shards x {cfg['records_per_shard']} records in {output_dir}")


if __name__ == "__main__":
    generate_synthetic_data()