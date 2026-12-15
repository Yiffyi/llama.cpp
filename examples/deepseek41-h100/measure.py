"""Synthetic, no user sessions or outputs in benchmark reports."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

work = Path(os.environ.get("RESULT_DIR", "/tmp/huihui-api-results"))
work.mkdir(exist_ok=True, parents=True)
client = build_opener(ProxyHandler({}))
url = "http://127.0.0.1:" + os.environ.get("PORT", "18091")
clk = time.perf_counter
model = "deepseek-v4.1-flash-abliterated"


def api(route, data=None, stream=False):
    req = Request(
        url + route,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        r = client.open(req, timeout=4000)
    except HTTPError as err:
        raise RuntimeError(err.read()[:600]) from err
    if stream:
        return r
    with r:
        return json.load(r)


def gpu():
    return [
        int(x)
        for x in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).split()
    ]


def query(label, payload, chat=False):
    payload = {
        "temperature": 0,
        "seed": 42,
        "cache_prompt": True,
        "stream": True,
        **payload,
    }
    if chat:
        payload.update(model=model, stream_options={"include_usage": True})
    t = clk()
    first = 0
    out = ""
    reason = ""
    timings = {}
    usage = {}
    text_first = 0
    slot = None
    truncated = False
    finish = None
    prev = None
    lat = []
    with api("/v1/chat/completions" if chat else "/completion", payload, True) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            if b"[DONE]" == line[6:].strip():
                break
            data = json.loads(line[6:])
            if data.get("error"):
                raise RuntimeError(data["error"])
            if "id_slot" in data:
                slot = data["id_slot"]
            if data.get("timings"):
                timings = data["timings"]
            if data.get("usage"):
                usage = data["usage"]
            truncated |= data.get("truncated", False)
            if chat and data.get("choices"):
                finish = data["choices"][0].get("finish_reason") or finish
            d = (
                data["choices"][0].get("delta", {})
                if chat and data.get("choices")
                else data
            )
            if d.get("content") or d.get("reasoning_content"):
                if prev:
                    lat.append(clk() - prev)
                prev = clk()
            out += d.get("content") or ""
            reason += d.get("reasoning_content") or ""
            if not first and (out or reason):
                first = clk() - t
            if not text_first and out:
                text_first = clk() - t
    elapsed = clk() - t
    if truncated or not timings or not out:
        raise RuntimeError((label, truncated, timings, usage))
    row = dict(
        name=label,
        slot=slot,
        seconds=round(elapsed, 4),
        first=round(first, 4),
        text_first=round(text_first, 4),
        answer_sha256=hashlib.sha256(out.encode()).hexdigest(),
        **timings,
    )
    if lat:
        row.update(
            max_gap_ms=round(max(lat) * 1000, 2),
            p95_gap_ms=round(sorted(lat)[int(0.95 * len(lat))] * 1000, 2),
        )
    if usage:
        row["usage"] = usage
    if finish:
        row["finish_reason"] = finish
    print(
        label,
        "s",
        round(elapsed, 2),
        "TTFT",
        row["first"],
        "new",
        row["prompt_n"],
        "cache",
        row["cache_n"],
        "PP",
        round(row["prompt_per_second"], 1),
        "TG",
        round(row["predicted_per_second"], 1),
        "out",
        row["predicted_n"],
        flush=True,
    )
    msg = {"role": "assistant", "content": out}
    if reason:
        msg.update(reasoning_content=reason)
    return row, msg


def archive(n, seed=0):
    path = work / "tokens" / f"keys{n}-{seed}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return json.loads(path.read_text())

    def tokens(txt, add=False):
        return api("/tokenize", {"content": txt, "add_special": add})["tokens"]

    rng = random.Random(23456 + seed)
    codes = [
        "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(7))
        for i in range(3)
    ]
    intro = tokens(
        f"Index {seed}. Review this maintenance log for three special notices, then list the 3 verification codes for ORCHID, CEDAR and LARK in that order.\n",
        True,
    )
    marks = [
        tokens(
            f"\nPriority override for {k}: verification code = {c}. End of priority override.\n"
        )
        for k, c in zip(("ORCHID", "CEDAR", "LARK"), codes)
    ]
    end = tokens(
        "\nQuestion: Which three codes did the priority overrides give for ORCHID, CEDAR and LARK? Give the three exact codes first in order, then describe the rest of the records.\nAnswer:"
    )
    fill = n - len(intro) - sum(map(len, marks)) - len(end)
    pool = []
    i = 0
    while len(pool) < fill:
        rows = []
        for _ in range(800):
            i += 1
            rows.append(
                f"Record {i:06d}. Team {rng.randrange(1, 90)} at {rng.choice(['Paris', 'Osaka', 'Perth', 'Berlin', 'Nairobi', 'Austin'])} {rng.choice(['tested sensors', 'inspected a water meter', 'checked the relay', 'updated the records'])}. Reading {rng.randint(1, 80)}. Bin {rng.randrange(100, 980)}.\n"
            )
        pool += tokens("".join(rows))
    data = list(intro)
    start = 0
    for mark, pct in zip(marks, [0.05, 0.50, 0.95]):
        cut = int(fill * pct)
        data += pool[start:cut] + mark
        start = cut
    data += pool[start:fill] + end
    assert len(data) == n
    path.write_text(json.dumps([data, codes]))
    return data, codes


def run_long(n, seed):
    data, codes = archive(n, seed)
    row, msg = query(
        f"long-{n}-{seed}",
        {"prompt": data, "n_predict": 128, "ignore_eos": True, "cache_prompt": False},
    )
    row["keys"] = [code in msg["content"].upper() for code in codes]
    row["exact_size"] = row["prompt_n"] == n and row["predicted_n"] == 128
    print("long", seed, row["keys"], row["exact_size"], flush=True)
    return row


prompts = [
    "Write the Python source of a complete iterative mergesort function, followed by unit tests.\n\n```python\n",
    "A practical guide to designing effective software tests for a large team of developers.\n\nIntroduction\n",
]


def raw(k, i):
    return query(
        ("code", "prose")[k] + "-" + str(i),
        {
            "prompt": prompts[k],
            "n_predict": 256,
            "ignore_eos": True,
            "cache_prompt": False,
        },
    )[0]


def scenario(tag, which):
    file = work / (tag + ".json")
    p = api("/props")
    rows = []
    cfg = {
        "tag": tag,
        "slots": p["total_slots"],
        "ctx": p["default_generation_settings"]["n_ctx"],
        "rows": rows,
        "before": gpu(),
    }

    def save():
        cfg.update(after=gpu())
        file.write_text(json.dumps(cfg, indent=2) + "\n")

    def parallel(func, inputs):
        with cf.ThreadPoolExecutor(2) as pool:
            t = clk()
            res = list(pool.map(func, inputs))
            s = clk() - t
            rows.extend(res)
            rows.append(
                {
                    "name": "parallel-wall",
                    "seconds": s,
                    "tok_s": sum(x["predicted_n"] for x in res) / s,
                }
            )
            print("combined t/s", round(rows[-1]["tok_s"], 1))
            save()

    for phase in which:
        if phase == "quick":
            api("/completion", {"prompt": "hello!", "n_predict": 8, "temperature": 0})
            for i in range(3):
                for k in (0, 1):
                    rows.append(raw(k, i))
                    save()
            for i in range(2):
                parallel(lambda k, i=i: raw(k, "pair" + str(i)), (0, 1))
        elif phase == "pp":
            rows.append(run_long(16384, 1))
            save()
        elif phase == "pair":
            parallel(lambda k: run_long(8192, k), (2, 3))
        elif phase == "single-full":
            rows.append(run_long(261888, 4))
            save()
        elif phase in ("full", "full-input"):
            full_n = 262144 if phase == "full-input" else 261888
            if cfg["ctx"] < full_n + 128:
                raise ValueError(f"Need at least {full_n + 128} tokens per slot")
            for k in (4, 5):
                archive(full_n, k)
            parallel(lambda k, n=full_n: run_long(n, k), (4, 5))
        elif phase == "branch":
            for suffix in "XY":
                msg = (
                    "Preamble from release log 2028. "
                    + ("def _parse_record(r): return r.strip().lower()\n" * 1499)
                    + f"New pin is Q19{suffix}32.\n"
                    + ("def _log_record(r): return r.strip().upper()\n" * 384)
                    + "Exact new pin only."
                )
                row, m = query(
                    "branch-" + suffix,
                    {
                        "messages": [{"role": "user", "content": msg}],
                        "max_tokens": 24,
                        "reasoning_effort": "none",
                    },
                    True,
                )
                row["correct"] = f"Q19{suffix}32" in m["content"]
                rows.append(row)
                save()
        elif phase in ("chinese", "sampled"):
            tasks = [
                "只用一个 Python 代码块，实现支持 get、put、过期时间和容量限制的 LRUCache，标明复杂度并给出三个测试用例。",
                "请为刚接手后端项目的工程师写一份 500 字左右的排查指南，介绍怎样定位一次偶发的长尾延迟，列举具体的观测指标。",
            ]
            for i in range(3):
                options = (
                    {"temperature": 0.7, "top_p": 0.95, "seed": 42 + i}
                    if phase == "sampled"
                    else {"temperature": 0, "seed": 42}
                )
                for part, task in zip(("code", "prose"), tasks):
                    row, msg = query(
                        f"zh-{part}-{i}",
                        {
                            "messages": [{"role": "user", "content": task}],
                            "max_tokens": 2048,
                            "reasoning_effort": "none",
                            "cache_prompt": False,
                            **options,
                        },
                        True,
                    )
                    row["answer_chars"] = len(msg["content"])
                    row["sampling"] = options
                    rows.append(row)
                    save()
        elif phase == "chat":
            for effort in ("none", "low"):
                msgs = [
                    {
                        "role": "system",
                        "content": "You are an experienced Python developer. Use practical code and examples.",
                    },
                    {
                        "role": "user",
                        "content": "Write a Python function implementing a trie, with prefix search, insert, delete, and example unit tests, in one code block.",
                    },
                ]
                for i in range(2):
                    row, m = query(
                        f"chat-{effort}-{i}",
                        {
                            "messages": msgs,
                            "max_tokens": 4096 if effort == "low" else 2048,
                            "reasoning_effort": effort,
                        },
                        True,
                    )
                    row["answer_chars"] = len(m["content"])
                    row["think_chars"] = len(m.get("reasoning_content", ""))
                    msgs.append(m)
                    rows.append(row)
                    save()
                    msgs.append(
                        {
                            "role": "user",
                            "content": "Now state the time complexity of insertion in one short sentence.",
                        }
                    )
        elif phase == "mixed":
            data, _codes = archive(8192, 9)

            def mixed(k, data=data):
                if k:
                    time.sleep(0.8)
                    return query(
                        "incoming-8k",
                        {
                            "prompt": data,
                            "cache_prompt": False,
                            "n_predict": 80,
                            "ignore_eos": True,
                        },
                    )[0]
                return query(
                    "running-code",
                    {
                        "prompt": prompts[0],
                        "n_predict": 512,
                        "ignore_eos": True,
                        "cache_prompt": False,
                    },
                )[0]

            parallel(mixed, [0, 1])
        elif phase in ("stress", "serial"):

            def varied(k, i):
                n = (i * 83 + k * 59) % 233 + 80
                row, msg = query(
                    f"stress-{i}-{k}",
                    {
                        "prompt": f"Example {100 * i + k}\n" + prompts[k],
                        "n_predict": n,
                        "ignore_eos": True,
                        "cache_prompt": False,
                    },
                )
                assert (
                    row["predicted_n"] == n
                    and len(msg["content"]) > 8
                    and "�" not in msg["content"]
                )
                return row

            for i in range(10):
                if phase == "serial":
                    rows.extend(varied(k, i) for k in (0, 1))
                    save()
                else:
                    parallel(lambda k, i=i: varied(k, i), (0, 1))
        elif phase == "cache":
            history = {}
            for j in "ABCABC":
                if j not in history:
                    history[j] = [
                        {
                            "role": "system",
                            "content": f"{j} archive. Reply exactly as requested.",
                        },
                        {
                            "role": "user",
                            "content": f"NOTE: my tag is TEST{j}9042.\n"
                            + "def compute_score(val): return val + 12\n" * 1024
                            + "\nRepeat my exact tag. No other text.",
                        },
                    ]
                else:
                    history[j].append(
                        {
                            "role": "user",
                            "content": "Repeat my tag once more, nothing else.",
                        }
                    )
                row, m = query(
                    "cache-" + j + str(len(history[j])),
                    {
                        "messages": history[j],
                        "max_tokens": 32,
                        "reasoning_effort": "none",
                    },
                    True,
                )
                row["correct"] = f"TEST{j}9042" in m["content"]
                history[j].append(m)
                rows.append(row)
                save()
        else:
            raise ValueError(phase)
    if not all(
        all(r.get("keys", [True]))
        and r.get("correct", True)
        and r.get("exact_size", True)
        for r in rows
    ):
        raise ValueError(
            "At least one marker, response or size check failed: " + str(file)
        )
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test a local running llama.cpp API. Set PORT and RESULT_DIR to override defaults. Requests use both slots and change the prompt cache."
    )
    parser.add_argument(
        "phases",
        nargs="*",
        help="quick, pp, pair, mixed, cache, branch, chat, chinese, sampled, stress, serial, single-full, full or full-input",
    )
    parser.add_argument("--tag", default=time.strftime("test-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if Path(args.tag).name != args.tag:
        parser.error("Provide a name without directories")
    phases = args.phases or ["quick", "pp", "cache"]
    if not set(phases) <= {
        "quick",
        "pp",
        "pair",
        "mixed",
        "cache",
        "branch",
        "chat",
        "chinese",
        "sampled",
        "stress",
        "serial",
        "single-full",
        "full",
        "full-input",
    }:
        parser.error("Unknown phase")
    scenario(args.tag, phases)
    print("Saved results to", work / (args.tag + ".json"))
