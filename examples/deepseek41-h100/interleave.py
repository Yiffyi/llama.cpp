"""Verify two independent streams against serial generation and test client disconnects."""

import argparse
import concurrent.futures as cf
import json
import threading
import time
from pathlib import Path

from measure import api, prompts, query, work


def two_streams(fn):
    barrier = threading.Barrier(2, timeout=30)

    def launch(i):
        barrier.wait()
        return fn(i)

    with cf.ThreadPoolExecutor(2) as pool:
        return list(pool.map(launch, (0, 1)))


def abort_early(payload):
    payload = {**payload, "n_predict": 4000, "stream": True}
    with api("/completion", payload, stream=True) as r:
        count = 0
        for line in r:
            if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                continue
            if json.loads(line[6:]).get("content"):
                count += 1
                if count >= 16:
                    return {"cancelled_after_events": count}
    raise RuntimeError("Connection ended before cancellation")


def ensure_idle():
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        slots = api("/slots")
        if len(slots) == 2 and all(not s["is_processing"] for s in slots):
            return
        time.sleep(0.05)
    raise RuntimeError("Both slots must return to idle")


def verify_round(j):
    requests = [
        {
            "prompt": f"Task {i + j * 2} for library {j:03d}\n" + prompts[i],
            "id_slot": i,
            "n_predict": 141 + i * 30,
            "cache_prompt": False,
            "temperature": 0.7 if j % 2 == i else 0,
            "top_p": 0.95,
            "seed": j + 77,
            "ignore_eos": True,
        }
        for i in (0, 1)
    ]

    def ask(i, phase):
        row, _ = query(f"round-{j}-{phase}-{i}", requests[i])
        if row["predicted_n"] != requests[i]["n_predict"] or row["slot"] != i:
            raise ValueError("Wrong slot or output length")
        return row

    baseline = [ask(i, "serial") for i in (0, 1)]
    together = two_streams(lambda i: ask(i, "together"))
    cancel = j % 2
    partial = two_streams(
        lambda i: abort_early(requests[i]) if i == cancel else ask(i, "survivor")
    )
    ensure_idle()
    partial.append(ask(cancel, "recovered"))
    tested = together + [partial[1 - cancel], partial[-1]]
    matched = [
        r["answer_sha256"] == baseline[r["slot"]]["answer_sha256"] for r in tested
    ]
    return {
        "reference": baseline,
        "concurrent": together,
        "interrupted": partial,
        "matches": matched,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if Path(args.tag).name != args.tag or args.rounds < 1:
        p.error("Use a valid tag and a positive round count")
    if api("/props")["total_slots"] != 2:
        p.error("Run this on the two-slot API")
    ensure_idle()
    result = []
    for j in range(args.rounds):
        row = verify_round(j)
        result.append(row)
        cancel = j % 2
        matched = row["matches"]
        (work / (args.tag + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        print(f"Round {j}, interrupted slot {cancel}, exact {matched}", flush=True)
    if any(not all(r["matches"]) for r in result):
        raise SystemExit("At least one response differed from serial execution")


if __name__ == "__main__":
    main()
