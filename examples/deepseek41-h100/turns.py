"""OpenAI-compatible HTTP tests. No real tools or user data are used."""

import json
import sys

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


def context(tag, n):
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
        row.update(correct=key in msg["content"], free=gpu())
        result.append(row)
        p.write_text(json.dumps(result, indent=2) + "\n")
        if label == "cold" and (row["prompt_n"] != n or row["cache_n"] != 0):
            raise RuntimeError(f"Unexpected prompt size in first turn: {row}")
        if not row["correct"]:
            print("pin mismatch")
        msgs.extend(
            [msg, {"role": "user", "content": "State the BLUE project pin again."}]
        )
    if not all(row["correct"] for row in result):
        raise ValueError("A chat turn failed the pin check")
    return result


if __name__ == "__main__":
    if sys.argv[1] == "tool":
        tool_probe(sys.argv[2])
    else:
        context(sys.argv[2], int(sys.argv[1]))
