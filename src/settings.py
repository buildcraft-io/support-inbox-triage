"""Every setting that changes a result lives here, so nothing is scattered through the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Data files
RAW_TRAIN = ROOT / "data" / "raw" / "banking77_train.csv"
OOS_VAL = ROOT / "data" / "oos_val.csv"
OOS_TRAIN = ROOT / "data" / "oos_train.csv"
FIELD_A = ROOT / "data" / "field_a.csv"
FIELD_B = ROOT / "data" / "field_b.csv"
FROZEN = ROOT / "data" / "frozen_test.csv"
INTENT_MAP = ROOT / "client" / "intent_to_queue.csv"
KEYWORD_RULES = ROOT / "client" / "keyword_rules.csv"
SPLIT_DIR = ROOT / "data" / "splits"
TRAIN_SPLIT = SPLIT_DIR / "train.csv"
VAL_SPLIT = SPLIT_DIR / "val.csv"

# The split (DEC-001). Changing either value changes every number downstream.
SEED = 42
VAL_FRACTION = 0.15

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
HUMAN = "HUMAN"
OOS = "OUT_OF_SCOPE"

# Error sheet (requirement R5). Rule: the ERROR_SHEET_ROWS most confident validation misroutes,
# ties in a fixed random order from SEED. Written by src/error_sheet.py.
ERROR_SHEET = ROOT / "docs" / "ERROR_SHEET.csv"
ERROR_SHEET_ROWS = 30

# Fingerprint of the validation split (ids and texts), recorded when the split was frozen.
# `python src/predictions.py fingerprint` must print this value; if it does not, the split changed.
VAL_FINGERPRINT = "685edae969a218c38e8bab632e058bcb6444ef8100497356bb34dcfaf1fd8fa2"

# Baseline: TF-IDF plus logistic regression (requirements R2 and R4).
# Owner: Baseline and Operating-Point Owner. Threshold and fraud guard are chosen
# on validation only, from the trade-off chart; the decision is logged in docs/DECISIONS.md.
BASELINE_MODEL = ROOT / "models" / "baseline_v1.joblib"
BASELINE_THRESHOLD = 0.70    # below this top-queue probability, a person reads the message
BASELINE_FRAUD_GUARD = 0.20  # if the top queue is not FRAUD but P(FRAUD) is at least this, a person reads it

# Neural model: mean of word embeddings -> linear layer (requirements R3 and R4).
# Owner: Neural Model Owner. Threshold and fraud guard are chosen on validation only,
# with `python src/chart.py neural`; the decision is logged in docs/DECISIONS.md.
NEURAL_MODEL = ROOT / "models" / "neural_v1.pt"
NEURAL_VOCAB = ROOT / "models" / "neural_v1_vocab.json"
NEURAL_EMBED_DIM = 100     # length of each word vector
NEURAL_MAX_LEN = 40        # words kept per message (longer messages are cut)
NEURAL_BATCH = 64          # messages per training step
NEURAL_LR = 0.005          # Adam learning rate
NEURAL_MAX_EPOCHS = 60     # upper limit; the stopping rule usually ends earlier
NEURAL_PATIENCE = 3        # stop after 3 epochs without a lower validation loss
NEURAL_USE_OOS_TRAIN = True  # add the 100 out-of-scope training messages as an extra class
NEURAL_THRESHOLD = 0.90    # placeholder: choose it from the trade-off chart
NEURAL_FRAUD_GUARD = 0.20  # same rule as the baseline

# v2 neural model: MuRIL (Google's BERT pretrained on 17 Indian languages and their
# Latin-script versions), fine-tuned with `python src/v2/muril.py` on a free Kaggle GPU.
# Owner: Arsum Javaid. Every value below was written BEFORE training (DEC-009).
REWRITES = ROOT / "data" / "v2" / "train_rewrites.csv"   # 2,306 Indian-style rewrites (machine-made)
MURIL_NAME = "google/muril-base-cased"   # downloaded from Hugging Face the first time
MURIL_MODEL_DIR = ROOT / "models" / "muril_v2"   # ~950 MB, NOT committed (see .gitignore)
MURIL_MAX_LEN = 64         # word pieces kept per message (the script prints how many get cut)
MURIL_BATCH = 32           # messages per training step
MURIL_LR = 3e-5            # small: we adjust a pretrained model, we do not build one
MURIL_WARMUP = 0.10        # first 10% of steps: learning rate grows from 0
MURIL_WEIGHT_DECAY = 0.01  # AdamW weight decay
MURIL_MAX_EPOCHS = 6       # upper limit; the stopping rule usually ends earlier
MURIL_PATIENCE = 2         # stop after 2 epochs without a lower validation loss
MURIL_THRESHOLD = 0.90     # placeholder: choose it from `python src/chart.py muril`
MURIL_FRAUD_GUARD = 0.20   # same rule as the baseline
# The comparison run without rewrites is read at the same operating point
MURIL_NORW_THRESHOLD = MURIL_THRESHOLD
MURIL_NORW_FRAUD_GUARD = MURIL_FRAUD_GUARD