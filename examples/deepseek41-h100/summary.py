"""Summarize sequential SSE workloads, with optional pairwise output checks."""

import argparse
import collections
import json
import statistics
from pathlib import Path


def read_rows(file):
    reports = json.loads(file.read_text())
    rows = reports if isinstance(reports, list) else reports["rows"]
    if not rows or any("predicted_ms" not in r for r in rows):
        raise ValueError(f"{file} requires nonempty sequential timing records")
    return rows


def group(row):
    name = row.get("name", "")
    kind = row.get("kind") or next((k for k in ("prose", "code") if k in name), "other")
    temperature = row.get(
        "temperature", row.get("sampling", {}).get("temperature", "?")
    )
    stage = "follow" if row.get("follow") else "cold" if not row["cache_n"] else "cache"
    length = str(row["prompt_n"]) if stage == "cold" and row["prompt_n"] >= 4096 else ""
    return kind, str(temperature), row.get("effort", "none"), stage + length


def summarize(rows):
    def total(key):
        return sum(r.get(key, 0) for r in rows)

    def ratio(n, d):
        return round(n / d, 3) if d else None

    # llama-server counts the first token in prompt time. Sum exactly the
    # decode steps, so a short follow-up cannot inflate the generation rate.
    steps = sum(max(0, r["predicted_n"] - 1) for r in rows)
    hashes = sum(bool(r.get("answer_sha256")) for r in rows)
    result = {
        "n": len(rows),
        "pp": ratio(1000 * total("prompt_n"), total("prompt_ms")),
        "tg": ratio(1000 * steps, total("predicted_ms")),
        "median_tg": round(
            statistics.median(r["predicted_per_second"] for r in rows), 2
        ),
        "accept": ratio(total("draft_n_accepted"), total("draft_n")),
        "out": total("predicted_n"),
        "cache": total("cache_n"),
        "hashes": hashes,
        "wall_s": round(total("seconds"), 3),
    }
    for key in ("first", "text_first", "p95_gap_ms"):
        if all(key in row for row in rows):
            result["median_" + key] = round(statistics.median(r[key] for r in rows), 4)
    for key in ("key_found", "exact_id", "syntax_ok", "correct"):
        checked = [bool(r[key]) for r in rows if key in r]
        if checked:
            result[key] = f"{sum(checked)}/{len(checked)}"
    if all("finish_reason" in row for row in rows):
        result["eos"] = sum(r["finish_reason"] == "stop" for r in rows)
    return result


def summarize_file(file):
    groups = collections.defaultdict(list)
    for row in read_rows(file):
        groups[group(row)].append(row)
    return [
        {"file": file.stem, "group": "/".join(k), **summarize(v)}
        for k, v in groups.items()
    ]


def compare(a, b):
    left, right = read_rows(a), read_rows(b)

    def key(r):
        return (
            r.get("name"),
            group(r),
            r.get("seed", r.get("sampling", {}).get("seed", 42)),
            r.get("prompt_n") if not r["cache_n"] else None,
        )

    if [key(x) for x in left] != [key(x) for x in right]:
        raise ValueError(
            "Pairing requires the same cases, order, sampling and uncached prompt lengths"
        )
    if not all(x.get("answer_sha256") for x in left + right):
        raise ValueError("Missing answer hash")
    return {
        "pair": [a.stem, b.stem],
        "n": len(left),
        "same_hash": sum(
            x["answer_sha256"] == y["answer_sha256"] for x, y in zip(left, right)
        ),
        "same_count": sum(
            x["predicted_n"] == y["predicted_n"] for x, y in zip(left, right)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--pair",
        action="store_true",
        help="Compare two runs of the same sequential workload",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.pair and len(args.files) != 2:
        parser.error("--pair needs exactly two files")
    data = [r for path in args.files for r in summarize_file(path)]
    pairs = compare(*args.files) if args.pair else None
    if args.json:
        print(json.dumps({"groups": data, "pair": pairs}, indent=2))
        return
    print(
        f"{'file':16} {'kind/temp/effort/stage':28} {'n':>3} {'PP':>8} {'TG':>7} {'TG50':>7} {'TTFT50':>8} {'accept':>7} {'out':>7} {'EOS':>4}"
    )
    for r in data:

        def fmt(k, digits, r=r):
            return "-" if r.get(k) is None else f"{r[k]:.{digits}f}"

        print(
            f"{r['file']:16} {r['group']:28} {r['n']:3} {fmt('pp', 1):>8} {fmt('tg', 1):>7} {fmt('median_tg', 1):>7} {fmt('median_first', 4):>8} {fmt('accept', 3):>7} {r['out']:7} {r.get('eos', '-'):>4}"
        )
    if pairs:
        print(
            f"Identical answers {pairs['same_hash']}/{pairs['n']}, equal output lengths {pairs['same_count']}/{pairs['n']}"
        )


if __name__ == "__main__":
    main()
