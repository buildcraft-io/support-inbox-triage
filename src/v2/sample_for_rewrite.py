# v2, step 2a: pick the training messages that the LLM will rewrite in Indian style.
#
# What this file does:
#   takes 30 messages for each of the 77 intents from data/splits/train.csv
#   (seed 42), gives each one a target style, and saves them to
#   data/v2/rewrite_sources.csv
#
# WHY training messages only: rewriting a validation or test message would
#   put a copy of it into training, which is a leak (the model would have seen
#   the exam question).
# WHY 30 per intent: every intent gets the same number of Indian-style
#   examples (the smallest intent has exactly 30 training messages), and 2,310
#   new rows add Indian wording without drowning the 8,508 originals.
# WHY a style per row: we decide the mix (indian_english / hinglish / short)
#   instead of letting the LLM pick, so the mix is even and recorded.
#
# Run:  python src/v2/sample_for_rewrite.py

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PER_INTENT = 30
SEED = 42
STYLES = ["indian_english", "hinglish", "short"]

# ---------------------------------------------------------------
# 1. Load training messages (Banking77 only, not the out-of-scope ones)
# ---------------------------------------------------------------
train = pd.read_csv(ROOT / "data" / "splits" / "train.csv")
train = train[train["source"] == "banking77_train"]
print("Training messages:", len(train), "| intents:", train["intent"].nunique())

# ---------------------------------------------------------------
# 2. 30 per intent (or all of them, if an intent has fewer)
# ---------------------------------------------------------------
pieces = []
for intent, group in train.groupby("intent"):
    pieces.append(group.sample(n=min(PER_INTENT, len(group)), random_state=SEED))
picked = pd.concat(pieces).sort_values("id").reset_index(drop=True)

# ---------------------------------------------------------------
# 3. Give each row a style in turn, so each intent gets an even mix
# ---------------------------------------------------------------
picked["style"] = picked.groupby("intent").cumcount().map(lambda i: STYLES[i % len(STYLES)])

out = ROOT / "data" / "v2" / "rewrite_sources.csv"
out.parent.mkdir(parents=True, exist_ok=True)
picked[["id", "text", "intent", "style"]].to_csv(out, index=False)

print("Saved", len(picked), "rows to", out.relative_to(ROOT))
print(picked["style"].value_counts().to_string())
