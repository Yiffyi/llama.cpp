"""Append cached batches across bucket boundaries while checking answers."""

import json
import sys

from measure import api, query, work

seq = [int(a) for a in sys.argv[2:]] or [3200, 11384, 19410, 24600, 35980, 41700]
tag = sys.argv[1]


def tok(t, add=False):
    return api("/tokenize", {"content": t, "add_special": add, "parse_special": True})[
        "tokens"
    ]


a, b = api(
    "/apply-template",
    {
        "messages": [
            {
                "role": "user",
                "content": "Read the following log. When asked, output the last project identifier alone.\nFILLLOG",
            }
        ],
        "reasoning_effort": "none",
    },
)["prompt"].split("FILLLOG")
tape = tok(a, True)
body = tok(
    "".join(
        f"def parse_value_{i}(field): return field.strip().lower()  # Unit {i % 751}\n"
        for i in range(max(seq) // 12 + 10)
    )
)
head = list(tape)
rows = []
for n in seq:
    key = "MID-" + str(n)
    end = tok(
        "\nCurrent project identifier is "
        + key
        + ".\nLast project identifier? Reply only with the identifier."
        + b
    )
    pad = n - len(end) - len(head)
    if pad < 0 or pad > len(body):
        raise ValueError("Requested prompt length out of range")
    tape = head + body[:pad] + end
    assert len(tape) == n
    r, m = query(
        "offset" + str(n),
        {"prompt": tape, "temperature": 0, "n_predict": 24, "cache_prompt": True},
    )
    r["correct"] = key in m["content"]
    print("match", r["correct"], repr(m["content"][:72]), flush=True)
    rows.append(r)
    (work / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")

if not all(row["correct"] for row in rows):
    raise ValueError("Incorrect project identifier")
