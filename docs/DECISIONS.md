# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-000 | Example | Cap message length at 64 tokens | Example | Example |
| DEC-001 | Mon 7 Dec | Split: group repeats, stratify by intent, 15% validation, seed 42, plus 100 OOS in validation | Rishabh Kothari | Arsum Javaid (PR #2) |
| DEC-002 | Mon 7 Dec | Keep the 22 training texts that also appear in the frozen test, and report them | Rishabh Kothari | Arsum Javaid (PR #2) |
| DEC-003 | Mon 7 Dec | Keyword router is reference 1: it fails three of five terms on validation | Arsum Javaid | Chetan Verma (PR #4) |
| DEC-004 | Tue 8 Dec | Error sheet rule: the 30 most confident validation misroutes, ties in a seeded random order | Rishabh Kothari | Arsum Javaid (PR #3) |
| DEC-005 | Wed 9 Dec | Baseline operating point: threshold 0.70, fraud guard 0.20; all five terms pass on validation | Arsum Javaid | Rishabh Kothari (PR #10) |
| DEC-006 | Wed 9 Dec | A fair test: tune on validation only, check on field A and B, run the frozen test once per system at the freeze | Rishabh Kothari | Arsum Javaid (PR #11) |
| DEC-007 | Wed 9 Dec | Neural model: out-of-scope class, stop at lowest validation loss, threshold 0.90; all five terms pass on validation | Chetan Verma | Arsum Javaid (PR #13) |
| DEC-008 | Thu 10 Dec | Error-sheet change (R5): add an out-of-scope class to the baseline; tried, prediction only partly met, baseline_v1 kept | Arsum Javaid | Chetan Verma (PR #22) |
| DEC-009 | Mon 14 Dec | v2 MuRIL plan, written before training: data, settings, stopping rule, what counts as a win | Arsum Javaid | (teammate, in the PR) |

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day>, <name>. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it>.

### DEC-001 Fixed split of Banking77 train

- **Date and owner:** Mon 7 Dec, Rishabh Kothari. **Reviewed by:** Arsum Javaid, in pull request #2.
- **P, Partition:** `python src/data.py` writes `data/splits/train.csv` (8,508 rows) and `data/splits/val.csv` (1,595 rows: 1,495 Banking77 and 100 out of scope). Settings are in `src/settings.py`: `SEED = 42`, `VAL_FRACTION = 0.15`.
- **R, Reference first:** a plain random 85/15 row split would let the 31 repeated texts sit on both sides. `accept.py leaks` would then report validation rows that also appear in training.
- **O, One change:** group rows by normalised text (the rule in `client/accept.py`) before splitting, and stratify by intent so each intent keeps about 15% of its texts in validation.
- **V, Verified:** `accept.py leaks` reports 0 validation rows in training and 0 field sample A rows in training. Leak check passed.
- **Alternatives eliminated:** (a) 10% validation gives about 1,000 Banking77 rows, about 80 fraud messages. One fraud miss would then move the fraud rate by about 1.25 points, too coarse for a 4-in-240 term. (b) 20% validation leaves about 8,000 training rows, and the smallest intent (35 rows) would train on about 28. (c) Splitting by queue instead of intent could leave a small intent such as contactless_not_working with almost no validation rows.
- **E, Explain and record:** 15% gives 119 fraud messages in validation, enough to see a single miss, while every intent keeps at least about 30 training rows. The split is frozen after the Stage 2 gate (Tue 8 Dec, 23:59 IST).
- **What would change this decision:** a leak check failure once `data/field_b.csv` exists. `src/data.py` then drops the overlapping training texts, and we record a new entry.

### DEC-002 Training texts that also appear in the frozen test

- **Date and owner:** Mon 7 Dec, Rishabh Kothari. **Reviewed by:** Arsum Javaid, in pull request #2.
- **P, Partition:** the leak check on the DEC-001 split.
- **R, Reference first:** 22 training texts also appear in `data/frozen_test.csv`, for example "Where can I use my card?".
- **O, One change considered:** dropping the 22 rows from training.
- **V, Verified:** not applicable. The frozen test is not run before Thursday.
- **Alternatives eliminated:** (a) Drop them. This means choosing training data by looking at the test set, which is itself a form of tuning on the test. (b) Drop them from the test. The test is the client's file, hash-checked, and cannot change.
- **E, Explain and record:** keep the 22 rows. They come from the public Banking77 train file the bank pointed us to, and they can inflate the frozen-test result by at most 22 of 3,380 messages (0.7%). This goes in the README's known limitations.
- **What would change this decision:** the client asking us to exclude them.

### DEC-003 The bank's keyword router as the first reference

- **Date and owner:** Mon 7 Dec, Arsum Javaid. **Reviewed by:** Chetan Verma, in pull request #4.
- **P, Partition:** `data/splits/val.csv` from DEC-001.
- **R, Reference first:** `python src/keyword_router.py --input data/splits/val.csv --out results/val/keyword.csv`, scored into `results/val/keyword.json`:
  - Fraud missed: 45 of 119 (limit at most 1 of 119), FAIL.
  - Out of scope auto-routed: 2 of 100, PASS.
  - Misroutes among auto-routed: 265 of 1,137 (23.3%), FAIL.
  - Auto-routed: 71.3%, PASS.
  - Cost: Rs 66,518 per 1,000, FAIL.
- **O, One change:** none. This is the reference.
- **V, Verified:** field sample A is scored on Wednesday.
- **Alternatives eliminated:** not applicable for a reference.
- **E, Explain and record:** the client's first claim, "about one message in five lands in the wrong queue", is close to what we measure: 23.3% of auto-routed validation messages are misrouted. Of the 119 fraud messages, the router sends 46 to FRAUD, 28 to HUMAN, 20 to CARDS, 16 to CASH, 7 to CHARGES and 2 to TRANSFERS. The 45 fraud misses alone cost Rs 90,000 at Rs 2,000 each. Fraud is the term any learned system must fix first.
- **What would change this decision:** nothing. Every later system is compared against this reference.

### DEC-004 How the 30 rows of the error sheet are chosen

- **Date and owner:** Tue 8 Dec, Rishabh Kothari. **Reviewed by:** Arsum Javaid, in pull request #3.
- **P, Partition:** validation only, `data/splits/val.csv`. The fingerprint `685edae9...` is recorded in `src/settings.py`, and `python src/predictions.py fingerprint` checks it.
- **R, Reference first:** keyword router predictions, `results/val/keyword.csv`: 265 misroutes, of which 45 are fraud messages sent to a wrong queue and 2 are out-of-scope messages auto-routed. The router gives every match a confidence of 1.0, so all 265 tie.
- **O, One change:** `python src/error_sheet.py --pred <predictions>` takes the 30 most confident misroutes. Ties keep a fixed random order (seed 42), so the rule is the same for every system and reproducible.
- **V, Verified:** running it twice gives a byte-identical sheet. On the keyword router, the 30 rows span 6 gold labels (CHARGES 14, FRAUD 6, TOPUPS 5, ACCOUNT 2, CARDS 2, OUT_OF_SCOPE 1).
- **Alternatives eliminated:**
  - (a) Ties broken by id. The ids follow intent order, so all 30 keyword rows came from 4 queues (CARDS 13, TOPUPS 7, CHARGES 4, CASH 2) and none were fraud.
  - (b) A plain random 30. This ignores the confident mistakes, which are the costly ones, because the threshold cannot catch them.
  - (c) Only fraud misroutes. That fills the sheet with one tag and hides the ordinary misroutes that the misroute term depends on.
- **E, Explain and record:** the sheet is started from the keyword router today, because it is the only scored system so far. When `results/val/baseline.csv` exists, the same command refreshes it from the baseline (refused once any cause tag is filled), and Roles 2 and 3 tag the rows with `docs/ERROR_TAGS.md`.
- **What would change this decision:** if the 30 most confident baseline misroutes hold no fraud rows while fraud misses remain, we add a second sheet section for fraud misses and record it as a new entry.

### DEC-005 Operating point for the baseline: threshold 0.70, fraud guard 0.20

- **Date and owner:** Wed 9 Dec, Arsum Javaid. **Reviewed by:** Rishabh Kothari, in pull request #10.
- **P, Partition:** validation only, `data/splits/val.csv` from DEC-001 (1,595 messages: 119 fraud, 100 out of scope). Limits scaled to this size: fraud missed at most 1 of 119, out of scope auto-routed at most 10 of 100.
- **R, Reference first:** keyword router (DEC-003), `results/val/keyword.json`: fraud missed 45 of 119, misroutes 23.3%, cost Rs 66,518 per 1,000. Fails three of five terms.
- **O, One change:** TF-IDF (words and word pairs) plus logistic regression over the 77 intents, summed into the 7 queues with the client's map (`src/baseline.py`). Decision rule in `src/operating_point.py`: if the top queue's probability is below the threshold, a person reads the message; if the top queue is not FRAUD but P(FRAUD) is at least 0.20, a person reads it. Every threshold from 0.30 to 0.99 was swept with `python src/chart.py` (`results/val/baseline_sweep.csv`, `results/baseline_tradeoff.png`).
- **Result at the chosen point (0.70),** `results/val/baseline.json`: fraud missed 0 of 119, out of scope auto-routed 3 of 100, misroutes 9 of 1,157 (0.8%), auto-routed 72.5%, cost Rs 3,521 per 1,000. Passes all five terms on validation. Thresholds from 0.52 to 0.72 pass all five.
- **Alternatives eliminated** (numbers from `results/val/baseline_sweep.csv`):
  - (a) **0.40:** fraud missed 4 of 119 (limit 1) and out of scope auto-routed 12 of 100 (limit 10). Fails two safety terms, cost Rs 7,418.
  - (b) **0.54, the cheapest passing point:** cost Rs 2,520, auto-routed 82.8%, misroutes 1.4%, fraud missed 0. Rejected because it sits on the fraud edge: at 0.52 one fraud message leaks, at 0.51 two. On field sample A it leaks 4 of 90 fraud messages, against 1 of 90 at 0.70.
  - (c) **0.80:** auto-routed 62.5%, below the 70% term. Fails.
- **V, Verified where we did not tune:** field sample A (360 CLINC150 messages, other writers), `results/field/a_baseline.json`, at 0.70: auto-routed 21.7%, misroutes 3 of 78 (3.8%), fraud missed 1 of 90, cost Rs 15,289 per 1,000. The model is far less confident on other people's wording, so most messages go to a person. This is evidence against the client's third claim ("our customers write the same way as the messages in your data"). We looked at field A for the other candidates only after choosing; we did not move the threshold to fit it.
- **E, Explain and record:** 0.70 costs about Rs 1,000 more per 1,000 messages than 0.54 (about Rs 40,000 a week at 40,000 messages), but keeps a margin on the fraud term, where one leaked message costs Rs 2,040 and leaves a card live. It also matches the break-even from the cost model: auto-routing costs about 40 x (1 - p) in expected misroutes against Rs 12 for a person, so auto-routing pays only when p is above 0.70. Against the keyword router it saves about Rs 63,000 per 1,000 messages on validation.
- **Known risk:** auto-routed is 72.5%, only 2.5 points above the 70% term. The fraud guard of 0.20 has not been compared with other values yet.
- **What would change this decision:** a fraud guard sweep that shows a lower threshold with zero fraud leaks and more margin on the 70% term; or the error sheet (R5) showing a fix that raises confidence on correct messages.

### DEC-006 What counts as a fair test

- **Date and owner:** Wed 9 Dec, Rishabh Kothari. **Reviewed by:** Arsum Javaid, in pull request #11.
- **P, Partition:** three files, each with one job, all scored by `client/accept.py`:
  - `data/splits/val.csv` (1,595 rows, fingerprint `685edae9...`, unchanged since Mon 7 Dec: `python src/predictions.py fingerprint` prints PASS) is the only file used to choose a model, a threshold or a fraud rule.
  - `data/field_a.csv` (360 rows) and `data/field_b.csv` (40 rows, when it lands) are read once per saved model, never tuned on. They test wording the training data never saw.
  - `data/frozen_test.csv` (3,380 rows, SHA-256 matches the client's copy) is run once per system at `v1-freeze` on Thu 10 Dec, after the error-sheet change is merged. `results/test_runs.log` does not exist yet, so there are 0 runs on record.
- **R, Reference first:** the baseline's validation result alone, `results/val/baseline.json`: auto-routed 1,157 of 1,595 (72.5%), misroutes 9 of 1,157 (0.8%), fraud sent to a wrong queue 0 of 119, out of scope auto-routed 3 of 100, Rs 3,521 per 1,000. All five terms pass.
- **O, One change:** add field sample A, scored at the same operating point with no retraining (`python src/evaluate_field_a.py`, then `accept.py score`), into `results/field/a_baseline.json`: auto-routed 78 of 360 (21.7%), misroutes 3 of 78 (3.8%), fraud sent to a wrong queue 1 of 90 (at the limit of 1), Rs 15,289 per 1,000. Three of the four applicable terms fail.
- **V, Verified where we did not tune:** the predictions in `results/field/a_baseline.csv` were reproduced from `models/baseline_v1.joblib` by `src/evaluate_field_a.py`: 0 of 360 queues differ, and no confidence differs by more than 0.001. The leak check still reports 0 field A rows in training. Field A shares 0 texts with validation and 0 with training.
- **Alternatives eliminated:**
  - (a) Report validation only. The baseline passes all five terms there, yet routes only 21.7% of field A automatically. Validation alone would have told the bank the opposite of what new wording shows.
  - (b) Tune the threshold on field A as well. Field A would then stop being an outside check, and `data/README.md` rule 1 forbids it. Its 360 rows also cover only five queues and no out-of-scope, so a threshold tuned there would ignore the out-of-scope term entirely.
  - (c) Run the frozen test now to see where we stand. Every look at the frozen test before the freeze is a chance to tune on it, and the log would show it. It stays at 0 runs until Thu 10 Dec.
  - (d) A random row split of Banking77 train with no grouping. The 31 repeated texts could sit on both sides and inflate validation (DEC-001).
- **E, Explain and record:** a fair test reports validation and both field samples side by side, every number from a file `accept.py` wrote, and keeps the frozen test for one run per system. The 50-point gap in auto-routing between validation (72.5%) and field A (21.7%) is the main finding for the client's third claim: the baseline is accurate where it is confident, but much less often confident on new wording. That is evidence for the neural model and the error-sheet change to be judged on field A, not only on validation.
- **What would change this decision:** a change in the split (the fingerprint check fails), a field B leak found by `accept.py leaks`, or the client asking for a different test protocol.
### DEC-007 Neural model: add an out-of-scope class, stop at the lowest validation loss, threshold 0.90

- **Date and owner:** Wed 9 Dec, Chetan Verma (model and stopping rule), with Arsum Javaid (operating point). **Reviewed by:** Arsum Javaid, in pull request #13.
- **P, Partition:** validation only, `data/splits/val.csv` from DEC-001 (1,595 messages: 119 fraud, 100 out of scope). Limits scaled to this size: fraud missed at most 1 of 119, out of scope auto-routed at most 10 of 100.
- **R, Reference first:** the baseline at its own operating point (DEC-005), `results/val/baseline.json`: fraud missed 0 of 119, out of scope 3 of 100, misroutes 0.8%, auto-routed 72.5%, cost Rs 3,521 per 1,000.
- **O, One change:** a PyTorch model, `src/neural.py`: word ids from a training-only vocabulary, `nn.EmbeddingBag(mode="mean")` with 100-dimensional vectors, one linear layer, cross-entropy loss, Adam (learning rate 0.005, batch 64, seed 42). The 100 out-of-scope training messages (`data/oos_train.csv`) are added as an extra class `out_of_scope`; its probability belongs to no queue, so an off-topic message gets low queue probabilities and goes to a person. Same decision rule as the baseline (`src/operating_point.py`), with its own threshold.
- **Stopping rule (written before training):** keep the weights from the epoch with the lowest validation loss; stop when validation loss has not improved for 3 epochs in a row. Training stopped at epoch 13; the best epoch was 10 (validation loss 0.5848, intent accuracy 84.9%). Loss log `results/neural_loss.csv`, curve `results/neural_loss.png`.
- **Result at the chosen point (0.90),** `results/val/neural.json`: fraud missed 0 of 119, out of scope auto-routed 6 of 100, misroutes 16 of 1,235 (1.3%), auto-routed 77.4%, cost Rs 3,110 per 1,000. Passes all five terms on validation. Thresholds from 0.84 to 0.95 pass all five (`results/val/neural_sweep.csv`, `results/neural_tradeoff.png`).
- **Alternatives eliminated:**
  - (a) **No out-of-scope class** (set `NEURAL_USE_OOS_TRAIN = False` to reproduce): no threshold passes. Even at 0.95, 14 of 100 off-topic messages are still auto-routed (limit 10), because the model is confidently wrong on text it was never shown.
  - (b) **Threshold 0.84, the lowest passing point:** fraud missed 1 of 119, exactly on the limit, and cost Rs 4,063. One more leak fails the term.
  - (c) **Threshold 0.80:** fraud missed 3 of 119 (limit 1), out of scope 10 of 100. Fails the fraud term; cost Rs 6,460.
  - (d) **Threshold 0.95:** passes, but auto-routes only 71.2%, 1.2 points above the 70% term, and costs more (Rs 3,679).
- **V, Verified where we did not tune:** field sample A (360 messages by other writers), `results/field/a_neural.json`, at 0.90: auto-routed 43.3%, misroutes 17 of 156, fraud missed **9 of 90**, cost **Rs 58,689** per 1,000. The baseline on the same sample (`results/field/a_baseline.json`) misses 1 of 90 fraud messages and costs Rs 15,289. The neural model is better on validation but much worse on other people's wording: it fits the Banking77 phrasing closely and stays confident when the wording changes.
- **E, Explain and record:** the neural model meets every term on validation at 0.90 and is Rs 411 cheaper per 1,000 than the baseline there. The field sample shows that this advantage does not survive new wording, and fraud leaks are the costliest mistake. Our current recommendation for the bank is the baseline; the neural model is the comparison system, until a change closes the field-sample gap.
- **What would change this decision:** a change from the error sheet (R5) that cuts fraud leaks on field sample A, for example more varied training wording or a stronger fraud guard, measured on validation and checked on field samples A and B.

### DEC-008 The one change from the error sheet: an out-of-scope class for the baseline (tried, not adopted)
 
- **Date and owner:** Thu 10 Dec, Arsum Javaid. **Reviewed by:** Chetan Verma, in pull request #22.
- **What the error sheet showed:** `docs/ERROR_SHEET.csv` holds the 30 most confident misroutes of the baseline's top-queue predictions on validation (`results/val/baseline_top.csv`, 165 misroutes in all). Arsum Javaid and Chetan Verma tagged every row independently, then agreed a final tag. Counts: two_queues 15, oos_as_banking 5, fraud_signal_missed 4, map_disagreement 3, negation 2, two_requests 1.
- **Priced in the client's money:** fraud_signal_missed 4 x Rs 2,040 = Rs 8,160; two_queues 15 x Rs 40 = Rs 600; oos_as_banking 5 x Rs 40 = Rs 200; map_disagreement Rs 120; negation Rs 80; two_requests Rs 40. Fraud is 4 rows of 30 but about 88% of the cost.
- **What is actionable at the operating point (DEC-005):** at threshold 0.70 and fraud guard 0.20, all 4 fraud rows already go to a person (confidence below 0.70, or stopped by the fraud guard), so validation shows 0 fraud missed. Lowering the guard to 0.15, 0.10 or 0.05 changes nothing on validation. Of the 165 misroutes, only 9 are auto-routed at 0.70, and 3 of those 9 are out-of-scope messages (rows 1, 4 and 6: "how can i root an android phone", "where do eggs come from", "how many countries in the world are democracies"). two_queues and map_disagreement are mostly label and map ambiguity, which a model change cannot fix. So the costliest tag we can act on is oos_as_banking.
- **P, Partition:** validation only, `data/splits/val.csv` from DEC-001; field sample A as the check where we did not tune (DEC-006).
- **R, Reference first:** baseline_v1 at 0.70 / 0.20, `results/val/baseline.json`: fraud missed 0 of 119, out of scope auto-routed 3 of 100, misroutes 9 of 1,157 (0.8%), auto-routed 72.5%, cost Rs 3,521 per 1,000.
- **O, One change:** `src/baseline_oos.py`, the same TF-IDF and logistic regression (C=10), plus the 100 out-of-scope training messages (`data/oos_train.csv`) as an extra class `out_of_scope` whose probability belongs to no queue (the rule Chetan used in DEC-007). Same threshold and fraud guard. Model `models/baseline_v2_oos.joblib`.
- **Prediction (written before the run):** out of scope auto-routed 3 -> 0 or 1; misroutes 9 -> 6 or 7; auto-routed about 72% (within 1 point); fraud missed stays 0; cost falls slightly.
- **Result,** `results/val/baseline_oos.json`: fraud missed 0 of 119 (as predicted); out of scope auto-routed **2** of 100 (predicted 0 or 1: only partly met); misroutes **8** of 1,150, 0.7% (predicted 6 or 7: not met); auto-routed 72.1% (as predicted); cost **Rs 3,549** per 1,000 (predicted a fall: it rose by Rs 28). Of the three out-of-scope rows, "root an android phone" now goes to a person (confidence 0.88 -> 0.20), but "where do eggs come from" (0.84 -> 0.84) and "democracies" (0.82 -> 0.74) are still auto-routed to ACCOUNT, and 6 banking messages that were auto-routed now go to a person.
- **Why the prediction missed:** 100 out-of-scope examples against 8,508 banking examples is a thin class. It catches messages that share words with the out-of-scope training set, but "where do eggs come from" shares its words with banking questions: "come from" appears in 25 banking training messages (for example "Where did this charge come from?") and in none of the 100 out-of-scope ones; "where do" appears in 61 banking messages and none of the out-of-scope ones.
- **V, Verified where we did not tune:** field sample A, `results/field/a_baseline_oos.json` against `results/field/a_baseline.json`: auto-routed 21.4% (was 21.7%), misroutes 3 of 77 (was 3 of 78), fraud missed 1 of 90 (unchanged), cost Rs 15,322 (was Rs 15,289). No gain on other people's wording.
- **Alternatives eliminated:** (a) a lower fraud guard targets the costliest tag, but changes nothing on validation at 0.70; picking it from field sample A would be tuning on a check set (DEC-006). (b) Character n-grams target unseen_word, which no row of the sheet carries. (c) Relabelling or a map change request for two_queues and map_disagreement is the client's call, not a model change; noted for the client.
- **E, Explain and record:** keep baseline_v1 at 0.70 / 0.20 as the recommended system for the freeze. The change removed one confident out-of-scope error but cost more than it saved and did not move field sample A. It is evidence that a 100-message out-of-scope class is too small to fix this tag.
- **What would change this decision:** a larger or more varied out-of-scope training set (several hundred messages of general questions) that cuts out-of-scope auto-routing on validation without raising the cost, checked on field samples A and B.

### DEC-009 v2: fine-tune MuRIL, plan written before training

- **Date and owner:** Mon 14 Dec, Arsum Javaid. **Reviewed by:** a teammate, in the pull request. Results go in a new entry (DEC-010); this entry is not edited after training.
- **Why a new model:** field sample A and B show that v1 is "shy, not wrong" on new wording: baseline auto-routes only 17.5% of field B, and the v1 neural model misses 9 of 90 fraud messages on field A (DEC-007). Both learned every word from Banking77 alone. MuRIL (Khanuja et al. 2021, `google/muril-base-cased`) is a BERT model pretrained on 17 Indian languages and their Latin-script versions, so it has already seen words like "nahi", "kab" and "paisa".
- **P, Partition:** tune on validation only, `data/splits/val.csv` from DEC-001 (1,595 messages: 119 fraud, 100 out of scope). Check on field A and B, never tune there. Frozen test once, at the v2 freeze (DEC-006).
- **R, Reference first:** baseline_v1 at 0.70 / 0.20 (DEC-005), `results/val/baseline.json`, and the v1 neural model (DEC-007), `results/val/neural.json`.
- **O, One change:** the model. Same 77 intents plus the `out_of_scope` class (100 messages, as in DEC-007), same intent-to-queue map, same decision rule (`src/operating_point.py`). Training data: `data/splits/train.csv` (8,508) + `data/v2/train_rewrites.csv` (2,306 machine-made Indian-style rewrites of training messages only; none comes from validation, checked) + `data/oos_train.csv` (100) = 10,914 messages.
- **Settings (all in `src/settings.py`, fixed now):** max 64 word pieces, batch 32, AdamW learning rate 3e-5 with 10% linear warm-up then linear decay, weight decay 0.01, gradient clipping 1.0, half precision on the GPU, seed 42, at most 6 epochs. One run per system: we do not try several seeds and keep the best.
- **Stopping rule (written before training):** keep the weights from the epoch with the lowest validation loss; stop when validation loss has not improved for 2 epochs in a row.
- **Comparison run (not frozen-tested):** the same script without the rewrites, `python src/v2/muril.py no_rewrites`, to show what the rewrites add on their own. Reported on validation and the field samples only.
- **Where:** Kaggle notebook, free GPU (T4). Weights (~950 MB) stay out of git; the predictions, loss log and `results/v2/muril_info.json` are committed.
- **What counts as a win (written now):** MuRIL replaces baseline_v1 as the recommended system only if (1) at a threshold chosen on validation it passes all five terms there, and (2) on field A it misses no more fraud than the baseline (1 of 90) at a lower cost than Rs 15,289 per 1,000, and on field B it auto-routes more than 17.5% with no more than 1 misroute. Otherwise baseline_v1 stays, and MuRIL is reported as the comparison.
- **Known risk:** fine-tuned BERT models are often over-confident (probabilities near 1.0 even when wrong), so the passing thresholds may sit at 0.95 or above. Validation is Banking77-style English, so it cannot show the Hinglish gain; that is why field B is the check that matters, and why ~150 real Indian validation messages are planned before the final threshold.
