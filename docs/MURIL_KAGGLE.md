# How to train MuRIL on Kaggle (v2, DEC-009)

The Codespace has no GPU: one MuRIL epoch would take hours there. A free Kaggle GPU does the whole run in about 10 to 20 minutes.

## One-time setup (Kaggle account)

1. Sign in at kaggle.com and verify your phone number (Settings → Phone verification). Without it, GPU and Internet stay off.

## The run

1. Kaggle → **Create → New Notebook**.
2. Right-hand panel → **Session options**: Accelerator **GPU T4 x2**, Internet **On**.
3. Paste each block below into its own cell.

```python
# Cell 1: get the code and data (the branch that holds src/v2/muril.py)
!git clone -b v2/muril https://github.com/buildcraft-io/support-inbox-triage.git
%cd support-inbox-triage
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
```

```python
# Cell 2: main run (train.csv + rewrites). Saves the model to models/muril_v2/
!python src/v2/muril.py
```

```python
# Cell 3: comparison run (train.csv only), to measure what the rewrites add
!python src/v2/muril.py no_rewrites
```

```python
# Cell 4: pack the small result files (not the 950 MB model) for the repo
!zip -r /kaggle/working/muril_results.zip results/v2 results/val/muril* results/field/*muril*
```

4. Top right **Save Version → Save & Run All (Commit)**. Kaggle reruns every cell in the background and keeps everything in `/kaggle/working`, including the model, as the notebook's output. That saved version is also our evidence of how the model was trained.
5. When it finishes: open the version → **Output** → download `muril_results.zip`.

## Back in the Codespace

Drag `muril_results.zip` into the repo root, then:

```bash
unzip -o muril_results.zip && rm muril_results.zip
python client/accept.py score --gold data/splits/val.csv --pred results/val/muril.csv --out results/val/muril.json
python client/accept.py score --gold data/splits/val.csv --pred results/val/muril_norw.csv --out results/val/muril_norw.json
python src/chart.py muril
```

`chart.py` prints the thresholds that pass all five terms on validation. Choose the operating point there (never on field A or B), set `MURIL_THRESHOLD` in `src/settings.py`, and write DEC-010.

## Rules (DEC-006, DEC-009)

- Do not change any `MURIL_*` setting after seeing a result; a new setting is a new decision entry.
- One run per system. Do not rerun with other seeds and keep the best.
- The frozen test runs once, at the v2 freeze, with the saved model.
