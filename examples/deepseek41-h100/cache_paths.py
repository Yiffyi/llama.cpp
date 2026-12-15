"""Compare token IDs and seeded completions with and without host-side caching."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import statistics
import time
from pathlib import Path

from measure import api, query, work


def tokenize(item):
    name, content, special = item
    start = time.perf_counter()
    ids = api(
        "/tokenize",
        {"content": content, "parse_special": special, "add_special": True},
    )["tokens"]
    elapsed = 1000 * (time.perf_counter() - start)
    return {
        "name": name,
        "token_count": len(ids),
        "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "ms": round(elapsed, 3),
    }


def bpe():
    sep = "<｜Assistant｜>"
    text = "记录🖋  cafe\u0301\tvalue_42 = 中文变量(1.2e-3)\r\n" * 480
    long = "".join(
        f" status={i % 7} row = {i:08d} key={i % 19}\n" for i in range(14500)
    )
    cases = [
        ("plain", text, True),
        ("raw", text + sep + "ok", False),
        ("special", text + sep + "ok", True),
        ("two-parts", text + sep + text, True),
        ("added", text + "is", True),
        ("nul", text + "\0tail", True),
        ("edited", text[:650] + "b" + text[651:], True),
        ("long", long, True),
        ("long-turn", long + sep + "new", True),
        ("merge", long[:-1] + "70", True),
    ]
    cold = list(map(tokenize, cases))
    assert len({r["sha256"] for r in cold}) == len(cold)
    warm = [tokenize(cases[-2]) for _ in range(5)]
    with cf.ThreadPoolExecutor(4) as pool:
        concurrent = list(pool.map(tokenize, cases * 3))
    expected = {r["name"]: r["sha256"] for r in cold}
    if not all(r["sha256"] == expected[r["name"]] for r in warm + concurrent):
        raise ValueError("Token IDs changed on a repeated or concurrent call")
    median = statistics.median(r["ms"] for r in warm)
    print(
        f"BPE {len(cold)} unique inputs, {len(concurrent)} concurrent calls, "
        f"long turn median {median:.1f} ms",
        flush=True,
    )
    return {"first": cold, "repeat_ms": [r["ms"] for r in warm]}


def sampling():
    prompt = (
        "foo(3) = x and 'bar'\n" * 610
        + "Find the most common variable in these examples. Then explain in detail "
        + "how to count occurrences efficiently in Python.\n"
    )
    settings = [
        ("default", {}),
        ("greedy", {"temperature": 0}),
        ("small", {"repeat_penalty": 1.25, "repeat_last_n": 20}),
        ("large", {"repeat_penalty": 1.1, "repeat_last_n": 539}),
        ("presence", {"presence_penalty": 0.31, "repeat_last_n": 512}),
        ("frequency", {"frequency_penalty": 0.07, "repeat_last_n": 128}),
        ("full", {"repeat_penalty": 1.1, "repeat_last_n": 8192}),
        ("dry", {"dry_multiplier": 0.6, "dry_penalty_last_n": 256}),
        ("custom", {"samplers": ["top_k", "top_p", "temperature"]}),
    ]
    rows = []
    for label, overrides in settings:
        row, _ = query(
            label,
            {
                "prompt": prompt,
                "n_predict": 70,
                "id_slot": 0,
                "ignore_eos": True,
                "seed": 192,
                "temperature": 0.7,
                "cache_prompt": bool(rows),
            }
            | overrides,
        )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--reference")
    parser.add_argument("--tokens-only", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("Invalid result name")
    report = {"bpe": bpe(), "sampler": [] if args.tokens_only else sampling()}
    (work / (args.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")

    def digest(r):
        return {row["name"]: row["sha256"] for row in r["bpe"]["first"]} | {
            row["name"]: row["answer_sha256"] for row in r["sampler"]
        }

    if args.reference:
        reference = digest(json.loads((work / (args.reference + ".json")).read_text()))
        mismatch = [k for k, v in digest(report).items() if reference.get(k) != v]
        if mismatch:
            raise ValueError(f"Content differs for {mismatch}")
        print(f"Matched {len(digest(report))} reference hashes")


if __name__ == "__main__":
    main()
