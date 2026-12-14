"""Time cold prefill, full generation and cached follow-up on the same HTTP conversation.

All project records and prompts are synthetic. Only hashes and timings are retained.
"""

import argparse
import ast
import hashlib
import json
import random
import re
from pathlib import Path

from measure import api, gpu, query, work

SYSTEM = "你是一名 Python 开发工程师。遵守当前需求，直接回答，不要重述用户问题。"
TASKS = {
    "code": (
        "写出一个可直接运行的 Python 3.11 模块，只使用标准库。"
        "模块应逐行读取前面的服务日志，按服务统计请求数、失败率和 p50/p95/p99，"
        "允许损坏的记录，按 p99 倒序打印表格。支持从标准输入或文件读取。"
        "给出实现、命令行入口、3 个 unittest 测试。把所属项目的变更编号写进模块注释。"
    ),
    "prose": (
        "写一份约 550 字的中文交接说明。开头写出项目变更编号。"
        "从记录中摘取几条原始数据，给接手者解释怎样查找长尾延迟，"
        "区分已知事实和待验证猜想，并写出验证改进效果的步骤。"
    ),
}
FOLLOW = "只回复变更编号，禁止添加其他文字。"


def inspect_code(text):
    """Check syntax and count test functions without executing the reply."""
    blocks = re.findall(
        r"```(?:python3?|py)\s*\n(.*?)```", text, re.IGNORECASE | re.DOTALL
    )
    valid = 0
    tests = 0
    for block in blocks:
        try:
            tree = ast.parse(block, feature_version=(3, 11))
        except (ValueError, SyntaxError):
            continue
        valid += 1
        tests += sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test")
            for node in ast.walk(tree)
        )
    return {"python_blocks": len(blocks), "syntax_ok": valid, "test_functions": tests}


def prompt_size(messages):
    rendered = api(
        "/apply-template", {"messages": messages, "reasoning_effort": "none"}
    )
    return len(
        api(
            "/tokenize",
            {"content": rendered["prompt"], "add_special": True, "parse_special": True},
        )["tokens"]
    )


def generate(n, kind):
    rng = random.Random(707)
    key = "PY-73QZ9"
    records = []
    for i in range(n // 14):
        service = rng.choice(("web", "cart", "billing", "search", "reports"))
        base = 8 if service != "reports" else 60
        ms = base + rng.randrange(120)
        code = 200
        if service == "reports" and i % 7 == 0:
            ms += 1900
            code = 504
        records.append(f"{i:06d} service={service} status={code} duration_ms={ms}\n")
    pos = n // 80
    records.insert(pos, f"IMPORTANT  本项目的变更编号是 {key}。\n")
    heading = "下面是若干服务的文本日志。每行以序号开头。\n"

    def msgs(lines, extra=0):
        return [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": heading
                + "".join(records[:lines])
                + "\n#"
                + (" X" * extra)
                + "\n"
                + TASKS[kind],
            },
        ]

    lo = 0
    hi = len(records)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if prompt_size(msgs(mid)) <= n - 4:
            lo = mid
        else:
            hi = mid
    if lo <= pos:
        raise ValueError("Too few records for the marker")
    extra = 0
    for _ in range(8):
        m = msgs(lo, extra)
        size = prompt_size(m)
        if size == n:
            return m, key
        extra += n - size
    raise ValueError(f"Failed to generate {n} tokens, last length {size}")


def run(tag, n, kinds, temperature, rounds, limit, followup):
    result = work / (tag + ".json")
    rows = []
    requests = {kind: generate(n, kind) for kind in kinds}
    for i in range(rounds):
        for kind in kinds:
            seq, key = requests[kind]
            messages = list(seq)
            for repeat in range(1 + int(followup)):
                label = f"{kind}-{n}-{'follow' if repeat else 'cold'}-{i}"
                params = {
                    "messages": messages,
                    "max_tokens": 32 if repeat else limit,
                    "reasoning_effort": "none",
                    "seed": 42 + i,
                    "temperature": 0 if repeat else temperature,
                    "top_p": 0.95 if temperature and not repeat else 1.0,
                    "cache_prompt": bool(repeat),
                }
                r, m = query(label, params, True)
                if kind == "code" and not repeat:
                    r.update(inspect_code(m["content"]))
                if repeat:
                    r["exact_id"] = m["content"].strip() == key
                r.update(
                    answer_sha256=hashlib.sha256(m["content"].encode()).hexdigest(),
                    key_found=key in m["content"],
                    free=gpu(),
                    temperature=params["temperature"],
                    seed=params["seed"],
                    kind=kind,
                    follow=bool(repeat),
                )
                rows.append(r)
                result.write_text(json.dumps(rows, indent=2) + "\n")
                if not repeat and (r["prompt_n"] != n or r["cache_n"] != 0):
                    raise ValueError("Uncached prompt length mismatch")
                messages.extend([m, {"role": "user", "content": FOLLOW}])
    print(
        f"Verified {sum(r['key_found'] for r in rows)}/{len(rows)} change IDs. {result}"
    )
    if not all(r["key_found"] for r in rows):
        raise ValueError("Missing project ID in one or more responses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("-n", type=int, default=16384)
    p.add_argument("--kinds", nargs="+", default=["code", "prose"], choices=list(TASKS))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--limit", type=int, default=3072)
    p.add_argument("--no-follow", action="store_true")
    args = p.parse_args()
    if (
        Path(args.tag).name != args.tag
        or args.n < 4096
        or args.rounds < 1
        or args.limit < 2
    ):
        p.error("Invalid tag or test parameters")
    run(
        args.tag,
        args.n,
        args.kinds,
        args.temperature,
        args.rounds,
        args.limit,
        not args.no_follow,
    )
