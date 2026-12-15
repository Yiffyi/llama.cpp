"""OpenAI-compatible HTTP tests. No real tools or user data are used."""

import argparse
import json
import time
from pathlib import Path

from measure import api, clk, gpu, model, query, work


def tool_probe(tag):
    p = work / (tag + ".json")
    out = []
    tool = {
        "type": "function",
        "function": {
            "name": "get_release",
            "description": "Fetch the internal release identifier for a named demo repository.",
            "parameters": {
                "type": "object",
                "properties": {"project": {"type": "string"}},
                "required": ["project"],
            },
        },
    }
    for effort in ["none", "low"]:
        msgs = [
            {
                "role": "system",
                "content": "You are a release assistant. Use get_release when asked. Do not infer identifiers.",
            },
            {
                "role": "user",
                "content": "Documents.\n"
                + ("class DemoRepository: pass\n" * 1470)
                + "\nCall get_release exactly once for project ocean. Then return only its release identifier, without any other words.",
            },
        ]
        payload = {
            "model": model,
            "messages": msgs,
            "reasoning_effort": effort,
            "temperature": 0,
            "seed": 42,
            "max_tokens": 1536,
            "tools": [tool],
            "cache_prompt": True,
        }
        for step in range(3):
            start = clk()
            response = api("/v1/chat/completions", payload)
            msg = response["choices"][0]["message"]
            row = dict(
                effort=effort,
                step=step,
                seconds=round(clk() - start, 4),
                **response["timings"],
            )
            row["usage"] = response.get("usage")
            msgs.append(msg)
            if step == 0:
                calls = msg.get("tool_calls", [])
                if len(calls) != 1:
                    raise ValueError("Unexpected tool count: " + str(len(calls)))
                call = calls[0]
                row["correct"] = (
                    call["function"]["name"] == "get_release"
                    and json.loads(call["function"]["arguments"])["project"] == "ocean"
                )
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": '{"identifier":"BC9G-P72K-831"}',
                    }
                )
            else:
                row["correct"] = "BC9G-P72K-831" in (msg.get("content") or "")
                if step == 1:
                    msgs.append(
                        {
                            "role": "user",
                            "content": "Repeat the identifier. Do not look it up again.",
                        }
                    )
            out.append(row)
            p.write_text(json.dumps(out, indent=2) + "\n")
            print(
                effort,
                step,
                row["correct"],
                round(row["seconds"], 2),
                row["cache_n"],
                row["prompt_n"],
                row["predicted_n"],
                flush=True,
            )
    if not all(row["correct"] for row in out):
        raise ValueError("A tool call or follow-up was incorrect")


def context(tag, n, idle=0):
    p = work / (tag + ".json")
    # Build synthetic text; use /apply-template + /tokenize to measure real chat template overhead.
    text = "def compute_result(n, m): return (n * 11 + m) % 17\n" * ((n // 16) + 256)
    tokens = api("/tokenize", {"content": text, "add_special": False})["tokens"]
    assert len(tokens) >= n
    key = "ZW7M-X8A2-971"
    pin = "Pin for archive BLUE = " + key + ".\n"
    question = "\nWhat is the BLUE project pin?"
    msgs = [
        {"role": "system", "content": "Return the exact project pin, nothing else."},
        {
            "role": "user",
            "content": "",
        },
    ]
    # Include all BOS, role and reasoning markers. Re-tokenization can merge a
    # token at a text boundary, so adjust until the server reports exactly n.
    if n < 128:
        raise ValueError("Use at least 128 tokens for this test")
    background = api("/detokenize", {"tokens": tokens[: n - 96]})["content"]
    padding = 1
    for _ in range(8):
        msgs[1]["content"] = pin + background + "\n#" + " X" * padding + question
        prompt = api("/apply-template", {"messages": msgs, "reasoning_effort": "none"})[
            "prompt"
        ]
        size = len(
            api(
                "/tokenize",
                {"content": prompt, "add_special": True, "parse_special": True},
            )["tokens"]
        )
        if size == n:
            break
        padding += n - size
    else:
        raise RuntimeError(f"Could not construct a chat prompt of {n} tokens")
    result = []
    for label in ("cold", "followup", "second", "third"):
        waited = 0
        if label == "second" and idle:
            print(f"Idle for {idle} seconds before the next turn", flush=True)
            t0 = clk()
            time.sleep(idle)
            waited = round(clk() - t0, 3)
        row, msg = query(
            label,
            {
                "messages": msgs,
                "max_tokens": 48,
                "reasoning_effort": "none",
                "cache_prompt": label != "cold",
            },
            True,
        )
        row.update(correct=key in msg["content"], free=gpu(), idle_seconds=waited)
        result.append(row)
        p.write_text(json.dumps(result, indent=2) + "\n")
        if label == "cold" and (row["prompt_n"] != n or row["cache_n"] != 0):
            raise RuntimeError(f"Unexpected prompt size in first turn: {row}")
        if waited and row["cache_n"] < n - 64:
            raise RuntimeError(f"Lost the initial prefix after {waited} s")
        if not row["correct"]:
            print("pin mismatch")
        msgs.extend(
            [msg, {"role": "user", "content": "State the BLUE project pin again."}]
        )
    if not all(row["correct"] for row in result):
        raise ValueError("A chat turn failed the pin check")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", help="tool or a target number of prompt tokens")
    parser.add_argument("tag")
    parser.add_argument("--idle-seconds", type=int, default=0)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.idle_seconds < 0:
        parser.error("Invalid result name or idle interval")
    if args.mode == "tool":
        if args.idle_seconds:
            parser.error("Idle checks require a numeric prompt length")
        tool_probe(args.tag)
    elif args.mode.isdecimal():
        context(args.tag, int(args.mode), args.idle_seconds)
    else:
        parser.error("Use tool or a numeric prompt length")
