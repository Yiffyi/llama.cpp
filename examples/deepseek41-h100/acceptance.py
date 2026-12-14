"""Controlled code edits and structured reading over synthetic inputs via chat SSE.

Compare Python syntax trees or parsed JSON. Never import or execute model output.
"""

import argparse
import ast
import json
import random
import re
from pathlib import Path

from measure import query, work

EDITS = [
    (
        "函数 changed 只应报告值不同的现有键。把条件里的 == 改为 !=，并把 sorted(a) 换成 sorted(a.keys() & b.keys())。",
        """from collections.abc import Mapping

def changed(a: Mapping[str, int], b: Mapping[str, int]) -> list[str]:
    keys = sorted(a)
    return [key for key in keys if a[key] == b[key]]

def totals(records: list[Mapping[str, int]]) -> dict[str, int]:
    result = {}
    for record in records:
        for key, value in record.items():
            result[key] = result.get(key, 0) + value
    return result
""",
        (
            ("sorted(a)", "sorted(a.keys() & b.keys())"),
            ("a[key] == b[key]", "a[key] != b[key]"),
        ),
    ),
    (
        "有序队列中 priority 越大越先出队，同级仍按 seq 升序。只把 put 中元组第一项替换为 -priority，并把 take 的返回值中的 priority 改为 -priority。",
        """import heapq

class Queue:
    def __init__(self):
        self.seq = 0
        self.data = []

    def put(self, name: str, priority: int) -> None:
        heapq.heappush(self.data, (priority, self.seq, name))
        self.seq += 1

    def take(self) -> tuple[str, int]:
        priority, _, name = heapq.heappop(self.data)
        return name, priority

    def __len__(self):
        return len(self.data)
""",
        (
            ("(priority, self.seq, name)", "(-priority, self.seq, name)"),
            ("return name, priority", "return name, -priority"),
        ),
    ),
    (
        "区间采用左闭右开。将次序判断 a > b 改为 a >= b，合并条件 start <= end 改为 start < end。把返回类型 list 改为 list[tuple[int, int]]。",
        """def normalize(a: int, b: int) -> tuple[int, int]:
    if a > b:
        raise ValueError("invalid interval")
    return a, b

def merge(items: list[tuple[int, int]]) -> list:
    pending = sorted(normalize(a, b) for a, b in items)
    result = []
    for start, stop in pending:
        if result:
            _, end = result[-1]
            if start <= end:
                result[-1] = (result[-1][0], max(end, stop))
                continue
        result.append((start, stop))
    return result
""",
        (
            ("a > b", "a >= b"),
            ("start <= end", "start < end"),
            ("-> list:", "-> list[tuple[int, int]]:"),
        ),
    ),
    (
        "Set the timeout default to 12.5. Change DEFAULT_REGION to 'west'. Replace the expression retries or 2 with 2 if retries is None else retries. Preserve the existing API and variable names.",
        """from dataclasses import dataclass

DEFAULT_REGION = "central"

@dataclass(frozen=True)
class Settings:
    region: str
    timeout: float
    retries: int

def build(region: str | None = None, timeout: float = 6.0, retries: int | None = None) -> Settings:
    region = region or DEFAULT_REGION
    count = retries or 2
    if timeout <= 0 or count < 0:
        raise ValueError("invalid configuration")
    return Settings(region, timeout, count)
""",
        (
            ("= 6.0", "= 12.5"),
            ('"central"', '"west"'),
            ("retries or 2", "2 if retries is None else retries"),
        ),
    ),
]


def edit(i):
    instruction, source, replacements = EDITS[i]
    expected = source
    for before, after in replacements:
        assert expected.count(before) == 1
        expected = expected.replace(before, after)
    prompt = (
        "按指示最小化修改以下 Python 3.11 文件，保留未涉及的代码。"
        "只输出一个包含完整文件的 python 代码块，不要解释。\n"
        + instruction
        + "\n```python\n"
        + source
        + "```"
    )
    return prompt, ast.dump(ast.parse(expected))


def extraction(i, count):
    rng = random.Random(1097 + i)
    entries = []
    pick = sorted(rng.sample(range(count), 6))
    expected = []
    for k in range(count):
        status = (
            "通过" if k in pick else rng.choice(["在审", "已关闭", "延期", "未通过"])
        )
        key = f"TX-{rng.randint(10000, 99999)}-{k:04d}"
        owner = rng.choice(["林", "许", "孙", "赵", "高", "邹", "何"])
        value = rng.randrange(100, 9900)
        entries.append(f"{key} | {owner} | {status} | {value}\n")
        if k in pick:
            expected.append({"ticket": key, "owner": owner, "minutes": value})
    prompt = (
        "以下各列依次为编号、负责人、状态和用时分钟数。\n"
        + "".join(entries)
        + "只提取状态完全等于“通过”的所有行，顺序保持不变。只输出 JSON 数组，"
        "每项包含 ticket 编号、owner 负责人和 minutes 整数三个字段。不要 Markdown 或说明。"
    )
    return prompt, expected


def check(kind, text, expected):
    if kind == "edit":
        match = re.fullmatch(
            r"```(?:python3?|py)\s*\n(.*?)```", text.strip(), re.DOTALL | re.IGNORECASE
        )
        if not match:
            return False, "format"
        try:
            observed = ast.dump(ast.parse(match[1], feature_version=(3, 11)))
        except (SyntaxError, ValueError, RecursionError):
            return False, "syntax"
    else:
        try:
            observed = json.loads(text)
        except (ValueError, RecursionError):
            return False, "format"
        if isinstance(observed, list) and any(
            not isinstance(x, dict) or type(x.get("minutes")) is not int
            for x in observed
        ):
            return False, "types"
    return (True, "ok") if observed == expected else (False, "mismatch")


def run(args):
    rows = []
    file = work / (args.tag + ".json")
    for i in range(len(EDITS)):
        cases = (("edit", edit(i)), ("extract", extraction(i, args.records)))
        for kind, (prompt, expected) in cases:
            params = {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": args.temperature,
                "top_p": 0.95,
                "seed": 42 + i,
                "reasoning_effort": "none",
                "cache_prompt": False,
                "max_tokens": 1024,
            }
            r, msg = query(f"{kind}-{i}", params, True)
            ok, status = check(kind, msg["content"], expected)
            r.update(
                kind=kind,
                case=i,
                seed=params["seed"],
                temperature=args.temperature,
                correct=ok and r["finish_reason"] == "stop",
                check=status,
            )
            rows.append(r)
            file.write_text(json.dumps(rows, indent=2) + "\n")
    for kind in ("edit", "extract"):
        selected = [r for r in rows if r["kind"] == kind]
        print(
            kind,
            sum(r["correct"] for r in selected),
            "/",
            len(selected),
            [r["name"] + "-" + r["check"] for r in selected if not r["correct"]],
        )
    if args.strict and not all(row["correct"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--records", type=int, default=512)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    if Path(a.tag).name != a.tag or not 6 <= a.records <= 8192 or a.temperature < 0:
        p.error("Invalid tag, record count or temperature")
    run(a)
