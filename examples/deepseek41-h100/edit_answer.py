"""Replay edited assistant turns with exact token prefixes and a known answer."""

import argparse
import hashlib
import json
from pathlib import Path

from combined import FOLLOW, generate
from measure import api, query, work


def tokens(text, add=False):
    return api(
        "/tokenize", {"content": text, "add_special": add, "parse_special": True}
    )["tokens"]


def run(tag, n, offsets, step):
    messages, key = generate(n, "code")

    def render(history):
        return api(
            "/apply-template", {"messages": history, "reasoning_effort": "none"}
        )["prompt"]

    initial = tokens(render(messages), True)
    marker = "CUT_ANSWER_HERE"
    suffix = render(
        messages
        + [
            {"role": "assistant", "content": marker},
            {"role": "user", "content": FOLLOW},
        ]
    ).split(marker)[1]
    if len(initial) != n:
        raise ValueError("Wrong prompt length")
    params = {"temperature": 0, "seed": 42, "id_slot": 0}
    out = api(
        "/completion",
        {
            **params,
            "prompt": initial,
            "n_predict": max(offsets) + 96,
            "return_tokens": True,
            "ignore_eos": True,
            "cache_prompt": False,
        },
    )
    generated = out["tokens"]
    if len(generated) < max(offsets) + 32 or out["truncated"]:
        raise ValueError("Insufficient generation")
    rows = [
        dict(
            name="original",
            **out["timings"],
            answer_sha256=hashlib.sha256(out["content"].encode()).hexdigest(),
        )
    ]
    for count in sorted(set(offsets), reverse=True):
        # Each new edit is earlier in the answer so its prefix is still in this slot.
        prefix = initial + generated[:count]
        tail = tokens("\n[edited]\n" + suffix)
        row, msg = query(
            f"edit-{count}",
            {**params, "prompt": prefix + tail, "n_predict": 18, "cache_prompt": True},
        )
        row.update(
            correct=msg["content"].strip() == key,
            replay=len(prefix) - row["cache_n"],
            shared=len(prefix),
        )
        rows.append(row)
        (work / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
        print("replay", row["replay"], "exact", row["correct"], flush=True)
    if not all(r["correct"] for r in rows[1:]):
        raise ValueError("Wrong identifier after editing an answer")
    if step and any(r["replay"] > step + 5 for r in rows[1:]):
        raise ValueError("More than one checkpoint interval had to be replayed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("-n", type=int, default=16384)
    p.add_argument("--offsets", nargs="+", type=int, default=[1907, 1321, 733])
    p.add_argument("--step", type=int, default=0)
    args = p.parse_args()
    if Path(args.tag).name != args.tag or args.n < 4096 or min(args.offsets) < 1:
        p.error("Invalid tag, prompt length or edit offset")
    run(args.tag, args.n, args.offsets, args.step)
