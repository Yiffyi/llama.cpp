"""Diverse chat prompts for single-client throughput at natural EOS."""

import argparse
import json
import statistics
from pathlib import Path

from combined import inspect_code
from measure import query, work

CASES = {
    "code": [
        "给一列闭区间，合并所有相交的区间。写出有类型注解的 Python 函数，并用 unittest 检查空输入、重复、负数和嵌套。只输出一个 Python 代码块。",
        "用 Python 标准库为项目实现一个递归统计目录内各扩展名文件数量的命令行工具。忽略符号链接和不可读目录，输出按文件数降序排列的 JSON。仅输出一个带完整实现和 3 个测试的 Python 代码块。",
        "帮我用 Python 3.11 实现一个内存任务队列。每个任务有唯一名称、优先级和创建时间，允许取消，按优先级从高到低取任务，同级先进先出。只用标准库，给出 3 个单元测试。放在一个代码块中。",
        "Write a Python 3.11 module to stream the last N nonempty lines from a text file using at most O(N) lines of memory. Include type hints and unittest cases for unicode, blank input and N=0. Reply with a single Python code block.",
    ],
    "prose": [
        "同组新人发现，线上接口每隔一会儿就出现一次很慢的请求，其他请求都很快。请写一份约 450 字的说明，讲清如何区分线程排队、下游依赖和缓存过期。给出可证伪的假说和需要的指标。",
        "一个团队要把单体项目拆分成几个服务，请你给负责上线的人写一份 500 字左右的建议，按依赖关系给出可回滚的迁移顺序，解释应该监控哪些信号。",
        "请用 500 字左右向产品经理解释为什么两种模型的平均响应时间差不多，聊天体验却不同。举一个数字例子，说明该如何做体验对比实验。",
        "Explain to a new developer how a streaming CSV parser handles escaped quotes, embedded newlines, and chunk boundaries. Include a concrete example and discuss error reporting. Use about 350 words.",
    ],
}


def run(tag, kinds, rounds, temperature, effort):
    result = work / f"{tag}.json"
    rows = []
    for repeat in range(rounds):
        for i in range(len(CASES["code"])):
            for kind in kinds:
                prompt = CASES[kind][i]
                label = f"{kind}-{i}-{repeat}"
                row, msg = query(
                    label,
                    {
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "top_p": 0.95,
                        "seed": 42 + repeat,
                        "max_tokens": 3072 if effort == "none" else 6144,
                        "cache_prompt": False,
                        "reasoning_effort": effort,
                    },
                    True,
                )
                row.update(
                    kind=kind,
                    case=i,
                    repeat=repeat,
                    temperature=temperature,
                    effort=effort,
                )
                if kind == "code":
                    row.update(inspect_code(msg["content"]))
                rows.append(row)
                result.write_text(json.dumps(rows, indent=2) + "\n")
    for kind in kinds:
        selected = [r for r in rows if r["kind"] == kind]
        # The first token comes from the last prefill pass. Use the same
        # number of decode steps as server_slot_stats::n_gen_steps().
        steps = sum(max(0, r["predicted_n"] - 1) for r in selected)
        elapsed_ms = sum(r["predicted_ms"] for r in selected)
        tg = 1000 * steps / elapsed_ms if elapsed_ms else 0.0
        median = statistics.median(r["predicted_per_second"] for r in selected)
        stopped = sum(r["finish_reason"] == "stop" for r in selected)
        print(
            f"{kind} median {median:.1f}, weighted {tg:.1f}, EOS {stopped}/{len(selected)}"
        )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--kinds", nargs="+", default=list(CASES), choices=list(CASES))
    p.add_argument(
        "--effort", choices=["none", "low", "medium", "high"], default="none"
    )
    args = p.parse_args()
    if Path(args.tag).name != args.tag or args.rounds < 1 or args.temperature < 0:
        p.error("Invalid tag, temperature or number of rounds")
    run(args.tag, args.kinds, args.rounds, args.temperature, args.effort)
