"""Single stream direct API. Use the same inputs across all candidate binaries."""

import hashlib
import json
import sys

from measure import api, archive, gpu, prompts, query, work

tag = sys.argv[1]
rows = []
out = work / (tag + ".json")


def run(label, payload, keys=None, chat=False):
    row, msg = query(label, {"cache_prompt": False, **payload}, chat)
    row["hash"] = hashlib.sha256(msg["content"].encode()).hexdigest()
    row["chars"] = len(msg["content"])
    if keys:
        row["keys"] = [s in msg["content"].upper() for s in keys]
        print(label, row["keys"], flush=True)
    rows.append(row)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    if keys and not all(row["keys"]):
        print("FAIL keys", flush=True)


for phase in sys.argv[2:]:
    if phase == "warm":
        api(
            "/completion",
            {
                "prompt": "Hello!",
                "n_predict": 24,
                "temperature": 0,
                "cache_prompt": False,
                "ignore_eos": True,
            },
        )
    elif phase[:2] == "pp":
        n = int(phase[2:])
        a, c = archive(n, 1)
        run("pp" + str(n), {"prompt": a, "n_predict": 96, "ignore_eos": True}, c)
    elif phase.startswith("decode"):
        for i in range(int(phase[6:] or "1")):
            for k, prompt in enumerate(prompts):
                run(
                    ("code", "prose")[k] + "-" + str(i),
                    {"prompt": prompt, "n_predict": 256, "ignore_eos": True},
                )
    elif phase == "longprofile":
        a, c = archive(262144, 1)
        run(
            "longprofile",
            {"prompt": a, "n_predict": 96, "ignore_eos": True, "cache_prompt": True},
            c,
        )
    elif phase == "profile":
        a, c = archive(3072, 2)
        run("trace", {"prompt": a, "n_predict": 96, "ignore_eos": True}, c)
    elif phase == "status":
        print("free", gpu(), flush=True)
    else:
        raise ValueError(phase)
