"""Three chats have the same long instructions but different work and answers."""

import json
import sys

from measure import query, work


def shared(tag):
    common = (
        "Copy only the current job identifier on request.\n"
        + "def list_files(folder): return sorted(folder.iterdir())\n" * 420
    )
    history = {}
    rows = []
    for label in "ABCABC":
        key = f"RJ-{label}-8372"
        if label not in history:
            history[label] = [
                {"role": "system", "content": common},
                {
                    "role": "user",
                    "content": f"Project {label}, job identifier = {key}.\n"
                    + f"def job_{label}(name): return name.upper()\n" * 150
                    + "\nGive the exact job identifier.",
                },
            ]
        else:
            history[label].append(
                {"role": "user", "content": "Repeat my identifier, only the code."}
            )
        messages = history[label]
        row, msg = query(
            label + str(len(messages)),
            {"messages": messages, "max_tokens": 32, "reasoning_effort": "none"},
            True,
        )
        row["correct"] = key in msg["content"]
        messages.append(msg)
        rows.append(row)
        (work / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
    if not all(row["correct"] for row in rows):
        raise ValueError("Unexpected answer")
    if not all(row["prompt_n"] < 64 for row in rows[3:]):
        raise ValueError("A follow-up had to recompute the common prefix or the job")


if __name__ == "__main__":
    shared(sys.argv[1])
