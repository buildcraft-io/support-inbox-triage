# v2, step 2b: ask Gemini to rewrite the picked messages in Indian style.
#
# What this file does:
#   reads data/v2/rewrite_sources.csv (2,310 rows), sends them to the Gemini
#   API in batches of 30 with the fixed prompt in prompts/hinglish_rewrite.md,
#   and saves every raw reply to data/v2/raw_replies/batch_NNN.json
#
# WHY save raw replies: they are the evidence of how the data was made. The
#   next script (merge_rewrites.py) checks and merges them; nothing is lost.
# WHY it resumes: the free tier allows only a limited number of requests per
#   minute and per day. Batches already saved are skipped, so you can simply
#   run it again later (even the next day) and it continues where it stopped.
# WHY JSON in and out: every reply must give back the same ids, so a dropped
#   or merged row is caught instead of shifting every label after it.
#
# Before running:
#   0. pip install google-genai==3.9.0
#   1. get a free API key at https://aistudio.google.com (API keys page)
#   2. in the terminal (never in a file):   export GEMINI_API_KEY="your key"
#   3. check in AI Studio which models your free tier allows, and their limits
#
# Run:  python src/v2/rewrite_with_gemini.py
#       GEMINI_MODEL=gemma-3-27b-it python src/v2/rewrite_with_gemini.py   (another model)

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
BATCH_SIZE = 30          # messages per request: 2,310 / 30 = 77 requests
WAIT_SECONDS = 15        # pause between requests, to stay under the per-minute limit
TEMPERATURE = 0.9        # some variety in wording; recorded in every reply file

SOURCES = ROOT / "data" / "v2" / "rewrite_sources.csv"
PROMPT = ROOT / "prompts" / "hinglish_rewrite.md"
OUT_DIR = ROOT / "data" / "v2" / "raw_replies"


# ---------------------------------------------------------------
# 1. Load the messages and the prompt, and cut them into batches
# ---------------------------------------------------------------
sources = pd.read_csv(SOURCES)
instructions = PROMPT.read_text()
OUT_DIR.mkdir(parents=True, exist_ok=True)

batches = [sources.iloc[i:i + BATCH_SIZE] for i in range(0, len(sources), BATCH_SIZE)]
todo = [n for n in range(len(batches)) if not (OUT_DIR / f"batch_{n:03d}.json").exists()]
print(f"{len(sources)} messages in {len(batches)} batches; {len(batches) - len(todo)} already saved, {len(todo)} to do")
if not todo:
    print("Nothing to do. Next: python src/v2/merge_rewrites.py")
    sys.exit(0)


# ---------------------------------------------------------------
# 2. Connect to Gemini (the key comes from the environment, never from a file)
# ---------------------------------------------------------------
if not os.environ.get("GEMINI_API_KEY"):
    sys.exit('No API key. In the terminal run:  export GEMINI_API_KEY="your key"')

from google import genai
from google.genai import types

client = genai.Client()   # reads GEMINI_API_KEY by itself
config = types.GenerateContentConfig(
    system_instruction=instructions,
    temperature=TEMPERATURE,
    response_mime_type="application/json",   # ask for JSON only, no extra text
)


# ---------------------------------------------------------------
# 3. One request per batch; save the raw reply with its details
# ---------------------------------------------------------------
for count, n in enumerate(todo):
    batch = batches[n]
    request = batch[["id", "text", "intent", "style"]].to_dict(orient="records")

    # WHY retry: 503 ("high demand") and 500 errors are temporary on Google's side,
    # so we wait a little longer each time and try again (30s, 60s, 120s, 240s).
    # A 429 (quota used up) or any other error stops the run: waiting will not help.
    reply = None
    for attempt in range(5):
        try:
            reply = client.models.generate_content(
                model=MODEL, contents=json.dumps(request, ensure_ascii=False), config=config)
            break
        except Exception as error:
            temporary = any(code in str(error) for code in ["503", "500", "UNAVAILABLE", "INTERNAL"])
            if temporary and attempt < 4:
                wait = 30 * 2 ** attempt
                print(f"Batch {n:03d}: server busy, waiting {wait}s and trying again ({attempt + 1} of 4)")
                time.sleep(wait)
            else:
                print(f"Batch {n:03d} stopped: {error}")
                print("Saved batches are kept. Run this script again later to continue.")
                sys.exit(1)

    record = {
        "batch": n,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_ids": batch["id"].tolist(),
        "reply_text": reply.text,          # exactly what Gemini sent back
    }
    (OUT_DIR / f"batch_{n:03d}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    print(f"Batch {n:03d} saved ({count + 1} of {len(todo)})")

    if count < len(todo) - 1:
        time.sleep(WAIT_SECONDS)

print("All batches saved. Next: python src/v2/merge_rewrites.py")
