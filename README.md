# Support Inbox Triage: routing support messages for an Indian digital bank

For every message that reaches the bank's support inbox, this system picks one of seven queues (FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH) or hands the message to a person when it is not confident, so the bank's triage team reads fewer messages and no fraud message waits in the wrong queue. On the frozen test of 3,380 messages, the recommended model (TF-IDF plus logistic regression) auto-routes 71.6%, misses 0 of 240 fraud messages and costs Rs 3,562 per 1,000 messages, against Rs 59,593 for the bank's keyword router and Rs 12,000 for a person reading every message. On real Indian wording (field sample B: UPI, KYC, Hinglish) it makes no wrong routes but hands 33 of 40 messages to a person, so Indian training wording is the next improvement.

**Live demo: [https://support-inbox-triage.streamlit.app/](https://support-inbox-triage.streamlit.app/)**. Type a support message and see the queue, the chance for each queue and the reason. It runs the frozen baseline (same rule as `src/predict.py`); messages you type are not stored. The free host puts the app to sleep when nobody uses it, so the first visit can take about 30 seconds.

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Comparison on validation (Stage 3)

Validation split, 1,595 messages (119 fraud, 100 out of scope); limits scaled to this size. Each system at its own operating point. Numbers from `results/val/*.json`, written by `client/accept.py score`.

| System | Threshold | Fraud missed (limit 1 of 119) | Out of scope auto-routed (limit 10 of 100) | Misroutes among auto-routed (limit 3%) | Auto-routed (at least 70%) | Cost per 1,000 (below Rs 12,000) | All five terms |
|---|---|---|---|---|---|---|---|
| Keyword router (the client's) | none | 45 | 2 | 23.3% | 71.3% | Rs 66,518 | Fail |
| TF-IDF plus logistic regression | 0.70 | 0 | 3 | 0.8% | 72.5% | Rs 3,521 | Pass |
| PyTorch model | 0.90 | 0 | 6 | 1.3% | 77.4% | Rs 3,110 | Pass |

On field sample A (360 messages by other writers, `results/field/a_*.json`) both models fall short: the baseline misses 1 of 90 fraud messages and costs Rs 15,289 per 1,000; the neural model misses 9 of 90 and costs Rs 58,689. The neural model wins on validation but does not hold up on new wording, so we currently recommend the baseline (DEC-005, DEC-007).

## Verdict on the frozen test

Frozen-test runs at tag `v1-freeze`: predictions made at commit `4df648a` (clean tree), results committed in `6232288`, written by `client/accept.py test`, one run per system (`results/test_runs.log`). Numbers copied from `results/final/*.json`.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84 | 9 | 547 of 2,418 (22.6%) | 2,418 of 3,380 (71.5%) | Rs 59,593 | FAIL |
| TF-IDF plus logistic regression | 0 | 8 | 13 of 2,420 (0.5%) | 2,420 of 3,380 (71.6%) | Rs 3,562 | PASS |
| PyTorch model | 1 | 18 | 24 of 2,631 (0.9%) | 2,631 of 3,380 (77.8%) | Rs 3,535 | PASS |

We recommend the bank ships the TF-IDF plus logistic regression baseline: it misses no fraud messages on the frozen test (the PyTorch model misses 1), and on field sample A it misses 1 of 90 fraud messages against the PyTorch model's 9.

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries
python client/build_data.py       # downloads and checks the data; builds the frozen test
python src/predict.py 'my card was stolen'      # route one message with the saved baseline, no training
python src/chart.py baseline                     # regenerate the threshold trade-off chart (results/baseline_tradeoff.png)
```

Use single quotes around a message: double quotes let bash expand `!`. Several quoted messages in one command are joined into one message, so run it once per message, or run `python src/predict.py` with no message to type messages one by one (type `quit` to stop).

Reproduce the result files from scratch, in this order:

```
python src/data.py                               # split and leak check (DEC-001, DEC-002)
python src/keyword_router.py --input data/splits/val.csv --out results/val/keyword.csv
python src/baseline.py                           # trains baseline_v1, writes results/val/baseline*.csv
python src/neural.py                             # trains the PyTorch model, loss log and curve
python src/predict_all.py --input data/frozen_test.csv --out results/final            # all three saved systems, no training
python src/predict_all.py --input data/field_b.csv --out results/field --prefix b_    # same, for field sample B
python client/accept.py score --gold data/splits/val.csv --pred results/val/baseline.csv --out results/val/baseline.json
```

Run the live demo on your own machine (opens on port 8501):

```
pip install -r demo/requirements.txt
python tools/check_demo.py                       # golden check: all 1,595 validation answers must match the frozen model
streamlit run demo/streamlit_app.py
```

Every number is written by `client/accept.py score` (or `accept.py test` for the frozen test). On a 2-core machine, `predict.py` and `chart.py` take about 1 second each and `baseline.py` about 15 seconds.

## Architecture

```mermaid
flowchart LR
  M[Incoming message] --> P[src/predict.py]
  S[src/settings.py<br>threshold 0.70, fraud guard 0.20] --> D
  P -->|empty, or no letters or digits| H[HUMAN: a person reads it, Rs 12]
  P --> B[models/baseline_v1.joblib<br>TF-IDF 1-2 grams + logistic regression<br>77 intent probabilities]
  B --> Q[src/operating_point.py<br>sum 77 intents into 7 queues<br>client/intent_to_queue.csv]
  Q --> D{decide}
  D -->|top queue below 0.70| H
  D -->|top queue not FRAUD but P FRAUD at least 0.20| H
  D -->|otherwise| R[Auto-route to one of 7 queues]
  R --> C[client/accept.py<br>scores predictions in rupees]
  H --> C
```

A message goes through the saved TF-IDF and logistic regression model, which gives a probability for each of the 77 Banking77 intents; `src/operating_point.py` adds these up into the bank's 7 queues using the client's own map. If the top queue is below the threshold, or any fraud signal is present while the top queue is not FRAUD, a person reads the message; otherwise it is auto-routed. Thresholds live in `src/settings.py`, not in the code, and every number we report comes from the client's scorer `client/accept.py`. The PyTorch model (`src/neural.py`, `models/neural_v1.pt`) uses the same decision rule with its own threshold, 0.90.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline operating point: threshold 0.70, fraud guard 0.20 | 0.40: fraud missed 4 of 119, out of scope 12 of 100 (fails). 0.54, the cheapest passing point: Rs 2,520 but on the fraud edge, and 4 of 90 fraud missed on field A. 0.80: auto-routed 62.5% (fails the 70% term). | `docs/DECISIONS.md` DEC-005 |
| Neural model: out-of-scope class, stop at lowest validation loss, threshold 0.90 | No out-of-scope class: no threshold passes (14 of 100 off-topic still auto-routed at 0.95). 0.84: fraud missed 1 of 119, exactly on the limit. 0.80: fraud missed 3 of 119 (fails). 0.95: auto-routed only 71.2%. | DEC-007 |
| The one change from the error sheet: an out-of-scope class for the baseline (tried, not adopted) | Lower fraud guard: changes nothing on validation. Character n-grams: no error-sheet row needs them. Relabelling two_queues rows: the client's call. Result of the change: out of scope 3 to 2, misroutes 9 to 8, cost Rs 3,521 to Rs 3,549, field A unchanged, so baseline_v1 kept. | DEC-008 |

**Stopping rule for the neural model:** Keep the weights from the epoch with the lowest validation loss; stop when validation loss has not improved for 3 epochs in a row (patience 3). Training stopped at epoch 13; best epoch 10.

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Baseline: auto-routed 78 of 360 (21.7%), misroutes 3 of 78 (3.8%), fraud sent to a wrong queue 1 of 90, Rs 15,289 per 1,000. Neural: auto-routed 43.3%, misroutes 17 of 156, fraud sent to a wrong queue 9 of 90, Rs 58,689 per 1,000 | `results/field/a_baseline.json`, `results/field/a_neural.json` |
| B | 40 messages written by people outside the team, in Indian context (UPI, KYC, Hinglish); labeller agreement 37 of 40 (92%), kappa 0.91 | Baseline: auto-routed 7 of 40 (17.5%), misroutes 0, fraud sent to a wrong queue 0 of 5, Rs 9,900 per 1,000. Neural: auto-routed 9 of 40, misroutes 2 of 9, fraud 0 of 5, Rs 11,300. Keyword: 8 misroutes of 22, fraud 1 of 5, Rs 63,400 | `results/field/b_*.json` |

The client's third claim, that its customers write the same way as the messages in our data, does not hold: the baseline auto-routes 72.5% on validation but only 21.7% on field A and 17.5% on field B. When it does auto-route on new wording it is rarely wrong (0 misroutes and 0 fraud missed on field B), so new wording costs the bank in messages read by a person, not in wrong queues.

### Field sample B (Product and Field Owner)

- 40 real messages collected from people outside the team, personal details removed, shuffled with seed 42 (`data/field_b.csv`, ids B01 to B40). 0 of them appear in training.
- Siddhi Zawar (`label_1`) and a second team member (`label_2`) labelled every message independently against `client/queues.md`. `python client/accept.py agree --file data/field_b.csv`: agreement on 37 of 40 (92%), Cohen's kappa 0.91.
- The 3 disagreements were settled together, checked against the client's intent map: B05 cash deposit not credited, TOPUPS vs CASH, agreed TOPUPS (`balance_not_updated_after_cheque_or_cash_deposit`); B06 unknown auto-debit, FRAUD vs ACCOUNT, agreed FRAUD (`direct_debit_payment_not_recognised`); B15 card blocked after wrong PINs, CARDS vs FRAUD, agreed CARDS (`pin_blocked`).
- Scored after the `v1-freeze` tag on the frozen models: no code or model changed (`python src/predict_all.py --input data/field_b.csv --out results/field --prefix b_`, then `accept.py score` per system).
- With 40 messages (5 fraud, 1 out of scope), each fraud message is 1/5 of the fraud term, so the numbers are a guide to the direction, not a verdict. The baseline fails only the auto-routed term (17.5% against 70%).

### How field sample A is evaluated (Data and Evaluation Owner)

- Field A is never trained or tuned on. Each saved model predicts it at the operating point chosen on validation, and the client's scorer produces the numbers:

  ```
  python src/evaluate_field_a.py
  python client/accept.py score --gold data/field_a.csv --pred results/field/a_baseline.csv --out results/field/a_baseline.json
  ```

- `src/evaluate_field_a.py` loads `models/baseline_v1.joblib` and the threshold and fraud guard from `src/settings.py`, writes `results/field/a_<system>.csv` and checks it against the scorer's contract. It reproduces the committed baseline predictions exactly (0 of 360 queues differ). The neural model is added there once its saved model lands.
- Same baseline, validation against field A (`results/val/baseline.json`, `results/field/a_baseline.json`):

| Term | Validation (1,595) | Field A (360) |
|---|---|---|
| Fraud sent to a wrong queue | 0 of 119 | 1 of 90 |
| Out of scope auto-routed | 3 of 100 | not applicable (none in field A) |
| Misroutes among auto-routed | 9 of 1,157 (0.8%) | 3 of 78 (3.8%) |
| Auto-routed | 72.5% | 21.7% |
| Cost per 1,000 | Rs 3,521 | Rs 15,289 |

- Why these three files make a fair test: `docs/DECISIONS.md` DEC-006. The split, the leak check and the data audit: DEC-001, DEC-002 and `docs/DATA_AUDIT.md`.

## v2 (in progress, tag `v2-improved` due Sun 20 Dec 2026)

| Change | Why | Where |
|---|---|---|
| Live web demo (B3-F1) | The judges asked for a working demo; the terminal `predict.py` was the only one | `demo/`, PR #28; checked by `tools/check_demo.py` (1,595 of 1,595 match) and `tests/test_router.py` |
| 2,306 Indian-style training rewrites | 0 training messages mention UPI, KYC, rupees or Hinglish; the baseline sends only 17.5% of field B by itself | `data/v2/train_rewrites.csv`, made by `src/v2/` with `prompts/hinglish_rewrite.md` (PR #29, #30). Machine-made with `gemini-3.5-flash-lite`, labels taken from Banking77, never from the LLM; only training messages were rewritten |
| Next: MuRIL (pretrained, trained on Indian languages) | To understand Indian and Hinglish wording | Tuned on validation only, then checked on field A and B; frozen test once per new system |

## Known limitations

- 22 training texts also appear in the frozen test; they can lift the frozen-test result by at most 22 of 3,380 messages (0.7%). Evidence: `python client/accept.py leaks`, DEC-002.
- Banking77 has no Indian payment vocabulary: 0 training rows mention UPI, KYC, rupees, NEFT or IMPS (`docs/DATA_AUDIT.md`, section 7). Field sample B is the only test of that gap.
- Field sample A covers five of the seven queues and has no out-of-scope messages, so it cannot test the TOPUPS, CASH or out-of-scope terms.
- On new wording both models are cautious: the baseline auto-routes 21.7% of field A and 17.5% of field B, far below the 70% term (`results/field/a_baseline.json`, `results/field/b_baseline.json`).
- Field sample B is small (40 messages, 5 fraud, 1 out of scope); one message moves the fraud result by 20 points.
- The out-of-scope training set has only 100 messages, too few to teach the baseline what off-topic text looks like (DEC-008).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Rishabh Kothari | Rishabh-Kothari-tech | Data and Evaluation Owner | Chapter 2 |
| Arsum Javaid | arsumjavaid-cs | Baseline and Operating-Point Owner | Chapter 3,6 |
| Chetan Verma | chetanverma-bit | Neural Model Owner | Chapter 4 |
| Siddhi Zawar | siddhi-zawar | Product and Field Owner | Chapter 1,5 |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, <length>. Chapters: <mm:ss member, part>; <...>.

| Start | Chapter | Member | Part |
|---|---|---|---|
| 00:00 | 1 | Siddhi Zawar | The client's problem in its money: the five terms and the cost of a fraud message in a wrong queue |
| <mm:ss> | 2 | Rishabh Kothari | Data, the leak-free split, the leak check, what counts as a fair test, field sample A |
| <mm:ss> | 3 | Arsum Javaid | Keyword router and baseline, and how the operating point was chosen |
| <mm:ss> | 4 | Chetan Verma | The neural model, its loss curve and stopping rule, and its own operating point |
| <mm:ss> | 5 | Siddhi Zawar | Field sample B, labeller agreement, and what the field samples say about the third claim |
| <mm:ss> | 6 | Arsum Javaid | Where we stand against the terms on validation, and the change planned for Thursday |

The start times come from `video/join_and_compress.ps1`, which joins the clips in `video/raw/`, compresses them below 50 MiB and prints this table.

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

We used Claude (Anthropic) as an assistant: to explain the brief, draft scripts that each owner then read line by line and ran (for example `src/predict_all.py`, checked to reproduce the validation predictions exactly), check numbers against the files `client/accept.py` wrote, and draft documentation. It did not write data or labels: the field sample B messages were collected from real people outside the team, and every label in field B, the audit sample and the error sheet was given by two team members independently. Thresholds and the recommendation were chosen by the team from validation numbers, and nothing was tuned on field samples or the frozen test. Chat logs are kept in `ai/`.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
