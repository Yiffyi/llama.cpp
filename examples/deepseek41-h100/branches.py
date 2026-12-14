"""Edit a shared prefix at decreasing offsets. Time replay after each fork."""

import argparse
import json

from measure import api, query, work


def tokens(text, add=False):
    return api(
        "/tokenize", {"content": text, "add_special": add, "parse_special": True}
    )["tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument(
        "positions",
        type=int,
        nargs="*",
        default=[99151, 90619, 63821, 45735, 28991, 15627, 7033],
    )
    args = parser.parse_args()
    template = api(
        "/apply-template",
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Read this log of past tasks. Use the current ticket only.\nFILLLOG",
                }
            ],
            "reasoning_effort": "none",
        },
    )["prompt"]
    prefix, suffix = template.split("FILLLOG")
    head = tokens(prefix, True)
    prompts = sorted(set(args.positions), reverse=True)
    if not prompts or prompts[-1] <= len(head):
        parser.error("all offsets must exceed the template size")
    body = tokens(
        "".join(
            f"def task_{i}(job): return job.get('ticket', {i % 157})\n"
            for i in range(max(prompts) // 10 + 12)
        )
    )
    tape = head + body
    if len(tape) < max(prompts):
        raise ValueError("insufficient source tokens")
    rows = []
    for i, n in enumerate(prompts):
        key = f"CI-{i}-{n}"
        end = tokens(
            f"\nCurrent ticket = {key}. Reply with this ticket alone." + suffix
        )
        r, m = query(
            "fork-" + str(n),
            {
                "prompt": tape[:n] + end,
                "temperature": 0,
                "n_predict": 24,
                "cache_prompt": True,
            },
        )
        r["correct"] = key in m["content"]
        r["branch_position"] = n
        rows.append(r)
        (work / (args.tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
    if not all(r["correct"] for r in rows):
        raise ValueError("incorrect ticket at one or more positions")
    print(f"Verified {len(rows)} answers.")


if __name__ == "__main__":
    main()
