"""Measure the first streamed token of short turns on a long, growing chat."""

import argparse
import json
import statistics
from pathlib import Path

from measure import api, query, work


def initial(n):
    msgs = [
        {
            "role": "system",
            "content": (
                "Track the current build ticket. Respond only with its exact ID. "
                "Keep the latest ID until the user changes it."
            ),
        },
        {"role": "user", "content": ""},
    ]
    log = "def normalize(value): return value.lower().strip()  # build.log\n"
    items = api("/tokenize", {"content": log * (n // 10 + 8), "add_special": False})
    preface = api("/detokenize", {"tokens": items["tokens"][: n - 120]})["content"]
    pad = 1
    for _ in range(10):
        msgs[1]["content"] = (
            preface
            + "\n#"
            + " X" * pad
            + "\nCurrent build ticket = CI-1700. Reply with the ID."
        )
        rendered = api(
            "/apply-template", {"messages": msgs, "reasoning_effort": "none"}
        )
        count = len(
            api(
                "/tokenize",
                {
                    "content": rendered["prompt"],
                    "add_special": True,
                    "parse_special": True,
                },
            )["tokens"]
        )
        if count == n:
            return msgs
        pad += n - count
    raise ValueError(f"Could not construct the initial {n}-token chat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("-n", type=int, default=16384)
    parser.add_argument("--rounds", type=int, default=24)
    args = parser.parse_args()
    if (
        not args.tag
        or args.tag != Path(args.tag).name
        or args.n < 256
        or args.rounds < 1
    ):
        parser.error(
            "Use a plain result name, at least 256 input tokens and a positive turn count"
        )
    messages = initial(args.n)
    key = "CI-1700"
    rows = []
    target = work / (args.tag + ".json")
    for i in range(args.rounds + 1):
        if i > 0:
            if i % 4 == 0:
                key = f"CI-{1700 + i}"
                prompt = f"Switch to build ticket {key}. What is the new ID?"
            elif i % 4 == 1:
                prompt = "Ticket ID?"
            elif i % 4 == 2:
                prompt = "请只返回当前的工单编号。"
            else:
                prompt = (
                    "The test runner finished. Keep the ticket unchanged.\n"
                    + "".join(f"test_normalize_{j} ... ok\n" for j in range(i % 12 + 1))
                    + "Which ticket ID are we working on?"
                )
            messages.append({"role": "user", "content": prompt})
        row, reply = query(
            f"turn-{i}",
            {
                "messages": messages,
                "reasoning_effort": "none",
                "max_tokens": 32,
                "cache_prompt": bool(i),
            },
            True,
        )
        row.update(follow=i > 0, correct=reply["content"].strip() == key)
        rows.append(row)
        target.write_text(json.dumps(rows, indent=2) + "\n")
        messages.append(reply)
        if not i and (row["prompt_n"] != args.n or row["cache_n"]):
            raise ValueError("The cold request did not evaluate the entire prompt")

    turns = rows[1:]
    first = sorted(r["first"] * 1000 for r in turns)
    print(
        f"TTFT in ms: median {statistics.median(first):.1f}, "
        f"p95 {first[(95 * len(first) - 1) // 100]:.1f}, max {max(first):.1f}. "
        f"Smallest reused prefix {min(r['cache_n'] for r in turns)}."
    )
    if not all(r["correct"] for r in rows):
        raise ValueError("The model returned an incorrect ticket or additional text")
    if not all(r["cache_n"] >= args.n - 8 for r in turns):
        raise ValueError("A turn dropped part of the long initial prefix")


if __name__ == "__main__":
    main()
