# v2 neural model: fine-tune MuRIL (a BERT model pretrained on Indian languages)
#
# Run it on a free Kaggle GPU (the Codespace CPU is far too slow), from the repo root:
#     python src/v2/muril.py               -> main run: train.csv + Indian-style rewrites
#     python src/v2/muril.py no_rewrites   -> comparison run: train.csv only
#
# What this file does:
#   1. loads train.csv (+ the 2,306 Indian-style rewrites) + the 100 out-of-scope messages
#   2. turns every message into MuRIL word pieces (its own tokenizer, max 64 pieces)
#   3. fine-tunes ALL of MuRIL + a new 78-way output layer (77 intents + out_of_scope)
#   4. logs train and validation loss every epoch, keeps the best epoch (stopping rule)
#   5. predicts validation, field A and field B, and saves the same CSV files as
#      src/neural.py, so chart.py and client/accept.py work unchanged
#
# WHY MuRIL and not our v1 neural model: v1 learns every word from our 8,500
#   messages only, so it has never seen "nahi", "kab" or "paisa". MuRIL was
#   pretrained by Google on 17 Indian languages AND their Latin-script versions
#   (Hinglish typed in English letters), so it already knows those words.
# WHY the same out_of_scope class and the same stopping rule as v1 (DEC-007):
#   so the only change is the model (one change at a time).
# WHY the frozen test is NOT predicted here: DEC-006. It runs once, at the
#   v2 freeze, after the threshold is chosen on validation.
#
# STOPPING RULE (written before training, DEC-009):
#   keep the weights from the epoch with the LOWEST validation loss;
#   stop when validation loss has not improved for MURIL_PATIENCE epochs in a row.

import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from settings import (TRAIN_SPLIT, VAL_SPLIT, FIELD_A, FIELD_B, OOS_TRAIN, SEED, OOS, QUEUES,
                      REWRITES, MURIL_NAME, MURIL_MODEL_DIR, MURIL_MAX_LEN, MURIL_BATCH, MURIL_LR,
                      MURIL_WARMUP, MURIL_WEIGHT_DECAY, MURIL_MAX_EPOCHS, MURIL_PATIENCE,
                      MURIL_THRESHOLD, MURIL_FRAUD_GUARD)
from operating_point import intents_to_queues, decide


# ---------------------------------------------------------------
# 0. Which run? Fix every random seed. Use the GPU if there is one.
# ---------------------------------------------------------------
use_rewrites = not (len(sys.argv) > 1 and sys.argv[1] == 'no_rewrites')
run_name = 'muril' if use_rewrites else 'muril_norw'

# Only for a quick test of this script with a tiny model; leave unset for real runs.
model_name = os.environ.get('MURIL_NAME', MURIL_NAME)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
use_fp16 = device == 'cuda'      # half precision on the GPU: about 2x faster, same results
print('Run:', run_name, '| model:', model_name, '| device:', device)
if device == 'cpu':
    print('WARNING: no GPU. In Kaggle: Settings -> Accelerator -> GPU T4 x2.')


# ---------------------------------------------------------------
# 1. Load the data (same rows as v1, plus the rewrites)
# ---------------------------------------------------------------
train = pd.read_csv(TRAIN_SPLIT)
train = train[train['queue'] != OOS][['text', 'queue', 'intent']]
if use_rewrites:
    rewrites = pd.read_csv(REWRITES)
    train = pd.concat([train, rewrites[['text', 'queue', 'intent']]])
    print('Added', len(rewrites), 'Indian-style rewrites (machine-made, training only)')

# Out-of-scope: an extra class whose probability belongs to no queue (as in DEC-007)
oos = pd.read_csv(OOS_TRAIN)
oos['intent'] = 'out_of_scope'
train = pd.concat([train, oos[['text', 'queue', 'intent']]]).reset_index(drop=True)

val = pd.read_csv(VAL_SPLIT)
val.loc[val['queue'] == OOS, 'intent'] = 'out_of_scope'

# Intents in alphabetical order -> class ids 0..77
intents = sorted(train['intent'].unique())
intent_to_id = {name: i for i, name in enumerate(intents)}
print('Train messages:', len(train), '| validation:', len(val), '| classes:', len(intents))


# ---------------------------------------------------------------
# 2. Text -> word pieces. MuRIL has its own vocabulary of ~197,000 pieces:
#    "nahi" -> ['nahi'], "withdrawl" -> ['with', '##dra', '##wl'].
#    No word is ever "unknown"; a new word is split into known pieces.
# ---------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)


def encode(texts):
    """List of messages -> ids and attention mask, padded/cut to MURIL_MAX_LEN pieces.
    The mask is 1 for a real piece and 0 for padding, so the model ignores the padding."""
    out = tokenizer(list(texts.fillna('').astype(str)), padding='max_length', truncation=True,
                    max_length=MURIL_MAX_LEN, return_tensors='pt')
    return out['input_ids'], out['attention_mask']


# How many messages are longer than MURIL_MAX_LEN? (they get cut; should be ~0%)
lengths = [len(tokenizer(t)['input_ids']) for t in train['text'].astype(str)]
print(f'Pieces per message: median {int(np.median(lengths))}, max {max(lengths)}, '
      f'cut at {MURIL_MAX_LEN}: {np.mean(np.array(lengths) > MURIL_MAX_LEN):.2%}')

X_train, M_train = encode(train['text'])
y_train = torch.tensor([intent_to_id[i] for i in train['intent']])
X_val, M_val = encode(val['text'])
y_val = torch.tensor([intent_to_id[i] for i in val['intent']])


# ---------------------------------------------------------------
# 3. The model: pretrained MuRIL + a NEW output layer with 78 outputs.
#    The new layer starts random; everything is trained together (fine-tuning).
# ---------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=len(intents),
    id2label={i: name for i, name in enumerate(intents)},
    label2id=intent_to_id)
model.to(device)
loss_fn = torch.nn.CrossEntropyLoss()

# AdamW: Adam with weight decay (keeps weights small). A SMALL learning rate (3e-5,
# not v1's 0.005), because MuRIL already knows the language: we nudge it, not rebuild it.
optimizer = torch.optim.AdamW(model.parameters(), lr=MURIL_LR, weight_decay=MURIL_WEIGHT_DECAY)

# Warm-up: the learning rate grows from 0 over the first 10% of steps, then falls
# to 0 by the end. A big step at the start, while the new layer is still random,
# can damage what MuRIL learned in pretraining.
steps_per_epoch = (len(X_train) + MURIL_BATCH - 1) // MURIL_BATCH
total_steps = steps_per_epoch * MURIL_MAX_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(MURIL_WARMUP * total_steps), total_steps)
scaler = torch.amp.GradScaler('cuda', enabled=use_fp16)


def predict_scores(ids, mask):
    """Raw scores (logits) for many messages, in batches, without learning."""
    model.eval()
    all_scores = []
    with torch.no_grad():
        for start in range(0, len(ids), 128):
            b_ids = ids[start:start + 128].to(device)
            b_mask = mask[start:start + 128].to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
                scores = model(input_ids=b_ids, attention_mask=b_mask).logits
            all_scores.append(scores.float().cpu())
    return torch.cat(all_scores)


# ---------------------------------------------------------------
# 4. Training loop: forward -> loss -> backward -> step (same as v1)
# ---------------------------------------------------------------
best_val_loss = float('inf')
best_epoch = 0
epochs_without_improvement = 0
history = []

for epoch in range(1, MURIL_MAX_EPOCHS + 1):
    started = time.time()
    model.train()
    order = torch.randperm(len(X_train))
    total_loss = 0.0
    for start in range(0, len(X_train), MURIL_BATCH):
        batch = order[start:start + MURIL_BATCH]
        b_ids, b_mask, b_y = X_train[batch].to(device), M_train[batch].to(device), y_train[batch].to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
            loss = loss_fn(model(input_ids=b_ids, attention_mask=b_mask).logits, b_y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # cap very large steps
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(batch)
    train_loss = total_loss / len(X_train)

    # --- validation loss (no learning here) ---
    val_scores = predict_scores(X_val, M_val)
    val_loss = loss_fn(val_scores, y_val).item()
    val_acc = (val_scores.argmax(dim=1) == y_val).float().mean().item()

    history.append({'epoch': epoch, 'train_loss': round(train_loss, 4), 'val_loss': round(val_loss, 4),
                    'val_intent_accuracy': round(val_acc, 4), 'seconds': round(time.time() - started)})
    print(f'Epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | '
          f'val intent acc {val_acc:.3f} | {time.time() - started:.0f}s')

    # --- stopping rule ---
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        epochs_without_improvement = 0
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= MURIL_PATIENCE:
            print(f'Stopping: no improvement for {MURIL_PATIENCE} epochs.')
            break

print(f'Best epoch: {best_epoch} (val loss {best_val_loss:.4f})')
model.load_state_dict(best_weights)


# ---------------------------------------------------------------
# 5. Save the loss log, a short info file and (main run only) the model.
#    The model is ~950 MB: too big for GitHub, so it is NOT committed.
# ---------------------------------------------------------------
os.makedirs(os.path.join(ROOT, 'results', 'v2'), exist_ok=True)
pd.DataFrame(history).to_csv(os.path.join(ROOT, 'results', 'v2', f'{run_name}_loss.csv'), index=False)
info = {'run': run_name, 'model': model_name, 'train_messages': len(train), 'classes': len(intents),
        'best_epoch': best_epoch, 'best_val_loss': round(best_val_loss, 4), 'seed': SEED,
        'max_len': MURIL_MAX_LEN, 'batch': MURIL_BATCH, 'lr': MURIL_LR, 'device': device,
        'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
        'torch': torch.__version__}
with open(os.path.join(ROOT, 'results', 'v2', f'{run_name}_info.json'), 'w') as f:
    json.dump(info, f, indent=2)
print('Saved results/v2/' + run_name + '_loss.csv and _info.json')

if use_rewrites:
    model.save_pretrained(MURIL_MODEL_DIR)
    tokenizer.save_pretrained(MURIL_MODEL_DIR)
    print('Saved the model to', MURIL_MODEL_DIR)


# ---------------------------------------------------------------
# 6. Predict a file and save two CSVs (same format as v1):
#      <name>.csv        -> id, queue, confidence   (what accept.py scores)
#      <name>_probs.csv  -> id + the 7 queue probabilities (for chart.py)
# ---------------------------------------------------------------
def predict_file(input_path, output_path):
    df = pd.read_csv(input_path)
    ids, mask = encode(df['text'])
    intent_probs = torch.softmax(predict_scores(ids, mask), dim=1).numpy()

    # Drop the out_of_scope column before adding up: its probability belongs to no queue
    keep = [i for i, name in enumerate(intents) if name != 'out_of_scope']
    queue_probs = intents_to_queues(intent_probs[:, keep], [intents[i] for i in keep])

    queues, confidences = [], []
    for probs in queue_probs:
        queue, confidence = decide(probs, MURIL_THRESHOLD, MURIL_FRAUD_GUARD)
        queues.append(queue)
        confidences.append(round(float(confidence), 4))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame({'id': df['id'], 'queue': queues, 'confidence': confidences}).to_csv(output_path, index=False)
    probs_df = pd.DataFrame(queue_probs.round(6), columns=QUEUES)
    probs_df.insert(0, 'id', df['id'])
    probs_df.to_csv(output_path.replace('.csv', '_probs.csv'), index=False)
    print(f'Predicted {len(df)} messages -> {output_path}')


predict_file(str(VAL_SPLIT), os.path.join(ROOT, 'results', 'val', f'{run_name}.csv'))
predict_file(str(FIELD_A), os.path.join(ROOT, 'results', 'field', f'a_{run_name}.csv'))
predict_file(str(FIELD_B), os.path.join(ROOT, 'results', 'field', f'b_{run_name}.csv'))

print('\nDone. Download results/ and score it in the Codespace:')
print(f'python client/accept.py score --gold data/splits/val.csv --pred results/val/{run_name}.csv --out results/val/{run_name}.json')
