"""Verify exact output lengths and greedy prefix agreement across draft boundaries."""

import hashlib
import json
import sys

from measure import api, prompts, work

tag = sys.argv[1]
base = {
    "prompt": prompts[0],
    "temperature": 0,
    "seed": 42,
    "ignore_eos": True,
    "cache_prompt": False,
    "return_tokens": True,
}


def generate(n, **extra):
    r = api("/completion", {**base, "n_predict": n, **extra})
    assert (
        not r["truncated"]
        and r["timings"]["predicted_n"] == n
        and len(r["tokens"]) == n
    ), (n, r["timings"])
    return r


rows = []
full = generate(80)
for n in [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    16,
    17,
    20,
    25,
    30,
    35,
    62,
    63,
    64,
]:
    r = generate(n)
    rows.append(
        {
            "n": n,
            "prefix": r["tokens"] == full["tokens"][:n],
            "predicted": r["timings"]["predicted_n"],
            "draft": r["timings"].get("draft_n", 0),
            "eos": r.get("stop_type"),
        }
    )
    if not rows[-1]["prefix"]:
        print("mismatch", n)
out = work / (tag + ".json")
out.write_text(json.dumps(rows, indent=2) + "\n")
print(
    "budget checks",
    len(rows),
    sum(x["prefix"] for x in rows),
    hashlib.sha256(json.dumps(full["tokens"]).encode()).hexdigest(),
    flush=True,
)

if not all(row["prefix"] for row in rows):
    raise ValueError("A greedy prefix changed")
