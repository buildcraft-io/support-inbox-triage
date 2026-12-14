# Indian-style training rewrites: design (v2, step 2)

Date: 11 Dec 2026. Owner: Arsum Javaid. Size: a small project (scripts + one prompt + one data file).

## Why
v1 learned only Banking77's UK-style English: 0 training messages mention UPI, KYC, rupees or Hinglish. On field B (40 real Indian messages) the baseline sends only 17.5% by itself. v2 (MuRIL) needs Indian-style training examples. No public dataset of Hinglish banking messages with our 77 reasons exists, so we make one by rewriting our own training messages with an LLM, keeping each label, and spot-checking by hand. Prior art: the code-mix Snips work (content writers rewrote English utterances into Hinglish) and Banking77-ko (an LLM-translated Banking77).

## Goals
- About 30 rewrites per intent (77 x 30 = 2,310), each from one `data/splits/train.csv` message, keeping its intent.
- A mix of styles: Indian English, Romanized Hinglish (like field B), short or misspelled.
- Indian banking words (UPI, NEFT, IMPS, KYC, rupees, Rs) only where the meaning still fits the intent.
- A full record: the prompt, the script, the model name and date, and every raw reply, saved in the repo.
- A spot-check: two members independently mark 100 random rewrites "label still right? yes / no"; we report the rate.

## Non-goals
- No rewriting of validation, test, field A or field B messages (that would leak them into training).
- No training of MuRIL in this step.
- No new intents (UPI-only problems that fit no Banking77 intent are out of scope here).

## Anti-goals
- A rewrite whose meaning changed but kept the old label.
- Any row that cannot be traced back to its source message id.
- Presenting the rewrites as real customer messages.

## Approaches considered
1. Free Gemini API from a script (chosen): fast, reruns, full record. Free quotas are small (a few to a few hundred requests a day, depending on the model), so the script must resume where it stopped.
2. Open model on Kaggle GPU: fully reproducible, more setup, weaker Hinglish.
3. Rewriting in the chat: no record, hard to rerun.

## Design
- `prompts/hinglish_rewrite.md`: the fixed prompt (rules above, with examples of good and bad rewrites).
- `src/v2/sample_for_rewrite.py`: picks 30 training messages per intent (seed 42; all of them if an intent has fewer) -> `data/v2/rewrite_sources.csv` (`id,text,intent`).
- `src/v2/rewrite_with_gemini.py`: sends batches of 30 rows as JSON, asks for JSON back (`id`, `rewrite`, `style`); saves each raw reply in `data/v2/raw_replies/batch_NNN.json`; skips batches already saved, so it resumes after quota stops; waits between calls. The model name is a setting; the API key is read from the `GEMINI_API_KEY` environment variable, never written to a file.
- `src/v2/merge_rewrites.py`: checks every reply (each id comes back exactly once, rewrite not empty, not identical to the source), merges into `data/v2/train_rewrites.csv` (`id,source_id,text,intent,style`), and writes `data/v2/spot_check_100.csv` (100 random rows, empty `member_1`, `member_2`).
- Tests for the checker and merge (no API call needed).
- Free-tier note for the README: Google may use free-tier inputs to improve its models; we only send public Banking77 text.

## Left to the builder
- Exact prompt wording and examples.
- Batch size and wait time (settings at the top of the script).
