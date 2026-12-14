"""Read the actual numeric reasoning marker rendered by this server's chat template."""

import json
import re
import sys

from measure import api, work


def probe(tag):
    tasks = {
        "default": {},
        **{
            x: {"reasoning_effort": x}
            for x in ("none", "minimal", "low", "medium", "high", "max", "xhigh")
        },
        **{
            str(x): {"chat_template_kwargs": {"reasoning_effort": x}}
            for x in (1, 62, 85, 100)
        },
    }
    result = {}
    for label, fields in tasks.items():
        prompt = api(
            "/apply-template",
            {
                "messages": [{"role": "user", "content": "What is 7 plus 5?"}],
                **fields,
            },
        )["prompt"]
        level = re.search(r"Reasoning Effort:\s*(\d+)", prompt)
        result[label] = {
            "rendered_effort": int(level[1]) if level else None,
            "thinking": prompt.rstrip().endswith("<think>"),
        }
        print(label, result[label])
    (work / (tag + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    if result["none"]["thinking"] or result["85"]["rendered_effort"] != 85:
        raise ValueError("Unexpected template")


if __name__ == "__main__":
    probe(sys.argv[1])
