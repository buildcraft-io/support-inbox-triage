# v2, step 2c: check Gemini's replies and merge them into one training file.
#
# What this file does:
#   1. reads every saved reply in data/v2/raw_replies/
#   2. checks each one (check_batch below) and keeps only clean rows
#   3. writes data/v2/train_rewrites.csv      (the new Indian-style training rows)
#             data/v2/rewrite_problems.csv    (every row that was dropped, and why)
#             data/v2/spot_check_100.csv      (100 random rows for two people to check)
#
# WHY the label comes from our own file, never from the reply: the LLM only
#   writes text. If it could also send labels, a mistake there would go
#   straight into training.
# WHY drop a whole id when it appears twice: we cannot tell which of the two
#   rewrites is the right one, so we keep neither.
# WHY the leak check: if a rewrite happens to be word for word a validation,
#   test or field message, training on it would leak that message.
#
# Run:  python src/v2/merge_rewrites.py

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent


def normal(text):
    """Lower case, single spaces: so 'Hello  There ' and 'hello there' count as the same text."""
    return " ".join(str(text).lower().split())


def check_batch(requested, reply_text, leak_texts):
    """requested = the rows we sent (id, text, intent, style).
    Returns (good rows, problems). Each good row: source_id, text, intent, style."""
    good, problems = [], []
    asked = {row["id"]: row for row in requested}

    # 1. The reply must be a JSON list
    try:
        rows = json.loads(reply_text)
        assert isinstance(rows, list)
    except Exception:
        return [], [{"source_id": "", "problem": "reply is not a JSON list"}]

    # 2. Count how often each id came back
    counts = {}
    for row in rows:
        rid = str(row.get("id", "")) if isinstance(row, dict) else ""
        counts[rid] = counts.get(rid, 0) + 1

    for rid in asked:
        if rid not in counts:
            problems.append({"source_id": rid, "problem": "id missing from reply"})

    # 3. Check each returned row
    for row in rows:
        if not isinstance(row, dict):
            problems.append({"source_id": "", "problem": "row is not an object"})
            continue
        rid = str(row.get("id", ""))
        rewrite = str(row.get("rewrite", "")).strip()

        if rid not in asked:
            problems.append({"source_id": rid, "problem": "id was not requested"})
        elif counts[rid] > 1:
            if not any(p["source_id"] == rid and p["problem"] == "id appears more than once" for p in problems):
                problems.append({"source_id": rid, "problem": "id appears more than once"})
        elif rewrite == "":
            problems.append({"source_id": rid, "problem": "empty rewrite"})
        elif normal(rewrite) == normal(asked[rid]["text"]):
            problems.append({"source_id": rid, "problem": "copy of the source text"})
        elif normal(rewrite) in leak_texts:
            problems.append({"source_id": rid, "problem": "same text as a validation/test/field message"})
        elif row.get("style") != asked[rid]["style"]:
            problems.append({"source_id": rid, "problem": "wrong style"})
        else:
            good.append({"source_id": rid, "text": rewrite,
                         "intent": asked[rid]["intent"], "style": asked[rid]["style"]})
    return good, problems


if __name__ == "__main__":
    # ---------------------------------------------------------------
    # 1. What we asked for, and every text the model must never copy
    # ---------------------------------------------------------------
    sources = pd.read_csv(ROOT / "data" / "v2" / "rewrite_sources.csv")
    by_id = sources.set_index("id").to_dict(orient="index")

    leak_texts = set()
    for name in ["splits/val.csv", "frozen_test.csv", "field_a.csv", "field_b.csv"]:
        leak_texts |= {normal(t) for t in pd.read_csv(ROOT / "data" / name)["text"]}

    intent_to_queue = pd.read_csv(ROOT / "client" / "intent_to_queue.csv").set_index("intent")["queue"].to_dict()

    # ---------------------------------------------------------------
    # 2. Check every saved reply
    # ---------------------------------------------------------------
    files = sorted((ROOT / "data" / "v2" / "raw_replies").glob("batch_*.json"))
    if not files:
        sys.exit("No replies yet. First run: python src/v2/rewrite_with_gemini.py")

    all_good, all_problems, models = [], [], set()
    for f in files:
        record = json.loads(f.read_text())
        models.add(record["model"])
        requested = [dict(id=i, **by_id[i]) for i in record["requested_ids"]]
        good, problems = check_batch(requested, record["reply_text"], leak_texts)
        for p in problems:
            p["batch"] = f.name
        all_good += good
        all_problems += problems

    # ---------------------------------------------------------------
    # 3. Save the clean rows (new ids, label and queue from OUR files)
    # ---------------------------------------------------------------
    rewrites = pd.DataFrame(all_good)
    rewrites.insert(0, "id", [f"RW{i:05d}" for i in range(1, len(rewrites) + 1)])
    rewrites["queue"] = rewrites["intent"].map(intent_to_queue)
    rewrites["source"] = "gemini_rewrite"
    rewrites = rewrites[["id", "source_id", "text", "queue", "intent", "style", "source"]]
    rewrites.to_csv(ROOT / "data" / "v2" / "train_rewrites.csv", index=False)
    pd.DataFrame(all_problems, columns=["batch", "source_id", "problem"]).to_csv(
        ROOT / "data" / "v2" / "rewrite_problems.csv", index=False)

    # ---------------------------------------------------------------
    # 4. 100 random rows for the spot check (two people, separately)
    # ---------------------------------------------------------------
    sample = rewrites.sample(n=min(100, len(rewrites)), random_state=42)
    sample = sample.assign(source_text=sample["source_id"].map(lambda i: by_id[i]["text"]),
                           member_1="", member_2="")
    sample[["id", "intent", "source_text", "text", "member_1", "member_2"]].to_csv(
        ROOT / "data" / "v2" / "spot_check_100.csv", index=False)

    # ---------------------------------------------------------------
    # 5. Report
    # ---------------------------------------------------------------
    print(f"Replies: {len(files)} batches, model(s): {', '.join(sorted(models))}")
    asked = sum(len(json.loads(f.read_text())["requested_ids"]) for f in files)
    print(f"Kept {len(rewrites)} of {asked} rows asked for so far ({len(sources)} in total); "
          f"dropped {len(all_problems)} (see data/v2/rewrite_problems.csv)")
    if all_problems:
        print("To retry a batch: delete its file in data/v2/raw_replies/ and run rewrite_with_gemini.py again.")
    print(rewrites["style"].value_counts().to_string())
    print("Spot check sheet: data/v2/spot_check_100.csv (member_1 and member_2: yes = label still right, no = not)")
