"""
Re-run best baseline and proposed models, collect per-class F1.
"""
import os, sys, json, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from torch.utils.data import DataLoader
from transformers import RobertaTokenizer
from sklearn.metrics import classification_report, confusion_matrix

from data_utils import load_meld, build_windows, get_class_weights, NUM_CLASSES, ID2EMOTION
from dataset import MELDWindowDataset
from model import ContextAwareERC
from train import train_model

ROBERTA_NAME = "roberta-base"
BATCH_SIZE = 16
NUM_EPOCHS = 20
PATIENCE = 4
SEED = 42

device = torch.device("cuda")

print("Loading data...")
ds = load_meld()
train_windows = build_windows(ds["train"])
val_windows   = build_windows(ds["validation"])
test_windows  = build_windows(ds["test"])

all_train_labels = [l for w in train_windows for l in w["labels"]]
class_weights = get_class_weights(all_train_labels, NUM_CLASSES)

tokenizer = RobertaTokenizer.from_pretrained(ROBERTA_NAME)
train_ds = MELDWindowDataset(train_windows, tokenizer)
val_ds   = MELDWindowDataset(val_windows,   tokenizer)
test_ds  = MELDWindowDataset(test_windows,  tokenizer)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


def collect_flat(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            lbl  = batch["labels"].to(device)
            smask = batch["seq_mask"].to(device)
            out = model(ids, amask, seq_mask=smask)
            preds = out["predictions"]
            mask_np = smask.cpu().numpy().astype(bool)
            lbl_np  = lbl.cpu().numpy()
            for i, (pred_seq, m) in enumerate(zip(preds, mask_np)):
                if model.use_crf:
                    all_preds.extend(pred_seq)
                else:
                    all_preds.extend(np.array(pred_seq)[m].tolist())
                all_labels.extend(lbl_np[i][m].tolist())
    return all_preds, all_labels


results = {}
for name, use_context, use_crf in [
    ("Baseline",          False, False),
    ("Proposed",          True,  True),
    ("Ablation_no_CRF",   True,  False),
]:
    print(f"\nTraining {name}...")
    model = ContextAwareERC(NUM_CLASSES, roberta_name=ROBERTA_NAME,
                            use_context=use_context, use_crf=use_crf).to(device)
    model.class_weights = torch.tensor(class_weights, dtype=torch.float)
    train_model(model, train_ds, val_ds, device, NUM_CLASSES,
                num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE,
                patience=PATIENCE, class_weights=class_weights, seed=SEED)

    preds, labels = collect_flat(model, test_loader, device)
    target_names = [ID2EMOTION[i].capitalize() for i in range(NUM_CLASSES)]
    report = classification_report(labels, preds, target_names=target_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(labels, preds, target_names=target_names, zero_division=0))
    results[name] = report

out = os.path.join(os.path.dirname(__file__), "..", "results", "per_class.json")
with open(out, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved {out}")
