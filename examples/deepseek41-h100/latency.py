"""One short query arriving while another slot is prefilling 16K tokens."""

import sys

from measure import archive, cf, clk, json, query, time, work


def probe(tag):
    data, codes = archive(16384, 52)
    short = "A verification test. Give only the exact sum of 38 and 29. Answer:"

    def long():
        row, msg = query(
            "background",
            {
                "prompt": data,
                "cache_prompt": False,
                "id_slot": 0,
                "n_predict": 64,
                "ignore_eos": True,
            },
        )
        row.update(correct=all(c in msg["content"].upper() for c in codes))
        return row

    with cf.ThreadPoolExecutor(2) as pool:
        start = clk()
        a = pool.submit(long)
        time.sleep(0.6)
        b, msg = query(
            "foreground",
            {"prompt": short, "cache_prompt": False, "id_slot": 1, "n_predict": 12},
        )
        b.update(correct="67" in msg["content"])
        result = {"rows": [a.result(), b], "total_s": round(clk() - start, 4)}
        print([(row["name"], row["correct"], row["first"]) for row in result["rows"]])
        (work / (tag + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        if not all(row["correct"] for row in result["rows"]):
            raise ValueError("One or more responses failed the check")


if __name__ == "__main__":
    probe(sys.argv[1])
