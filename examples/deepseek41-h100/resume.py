"""Resume two previously measured 256K archives, then evict and restore one via RAM."""

import json
import sys

from measure import archive, gpu, query, work

tag = sys.argv[1]
full_n = int(sys.argv[2]) if len(sys.argv) > 2 else 261888
result = []
p = work / (tag + ".json")
for label, k in [
    ("idle_A", 4),
    ("idle_B", 5),
    ("third", 6),
    ("reload_A", 4),
    ("reload_B", 5),
]:
    n = full_n if k < 6 else 2048
    data, codes = archive(n, k)
    row, msg = query(
        label,
        {"prompt": data, "cache_prompt": True, "n_predict": 96, "ignore_eos": True},
    )
    row["keys"] = [code in msg["content"].upper() for code in codes]
    row["free_mib"] = gpu()
    result.append(row)
    p.write_text(json.dumps(result, indent=2) + "\n")
    print(label, row["keys"], row["free_mib"], flush=True)
if not all(all(row["keys"]) for row in result):
    raise ValueError("Archive retrieval failed")
if any(row["cache_n"] < full_n - 64 for row in result if row["name"] != "third"):
    raise ValueError("Unexpected prompt recomputation")
