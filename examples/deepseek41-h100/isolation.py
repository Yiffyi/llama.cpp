"""Check two active streams at the same positions and after switching slots.

Use the native completion endpoint on a dedicated, idle two-slot server.
A cold pair seeds unrelated prefixes of the same length. A second pair
reuses them. A third pair assigns the two inputs to the opposite slots.
"""

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from measure import archive, gpu, query, work


def pair(inputs, n, stage):
    gate = threading.Barrier(2, timeout=30)

    def ask(slot):
        owner = (1 - slot) if stage == "swap" else slot
        tokens, expected = inputs[owner]
        other = inputs[1 - owner][1]
        payload = {
            "prompt": tokens,
            "id_slot": slot,
            "n_predict": 96,
            "ignore_eos": True,
            "cache_prompt": stage == "cached",
        }
        gate.wait()
        row, msg = query(f"isolate-{n}-{stage}-{slot}", payload)
        content = msg["content"].upper()
        row.update(
            own=[key in content for key in expected],
            foreign=[key in content for key in other],
            correct_slot=row["slot"] == slot,
            exact_length=row["prompt_n"] + row["cache_n"] == n
            and row["predicted_n"] == 96,
            prefix_ok=row["cache_n"] >= n - 64
            if stage == "cached"
            else row["cache_n"] == 0,
            sha256=hashlib.sha256(msg["content"].encode()).hexdigest(),
        )
        row["ok"] = (
            all(row["own"])
            and not any(row["foreign"])
            and all(row[k] for k in ("correct_slot", "exact_length", "prefix_ok"))
        )
        return row

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(ask, [0, 1]))
    print(n, stage, [r["ok"] for r in rows], flush=True)
    return {
        "input": n,
        "stage": stage,
        "wall": perf_counter() - start,
        "rows": rows,
        "free_mib": gpu(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("sizes", type=int, nargs="*", default=[4096, 16385, 65536])
    args = parser.parse_args()
    result = []
    target = work / (args.tag + ".json")
    for n in args.sizes:
        inputs = [archive(n, seed) for seed in [4, 5]]
        for stage in ("cold", "cached", "swap"):
            result.append(pair(inputs, n, stage))
            target.write_text(json.dumps(result, indent=2) + "\n")
    if not all(r["ok"] for case in result for r in case["rows"]):
        raise SystemExit("Check slot placement, cache and retrieval in " + str(target))
    print("Verified", len(result) * 2, "responses on two slots.")


if __name__ == "__main__":
    main()
