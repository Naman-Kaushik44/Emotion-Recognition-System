"""
Training and evaluation loop.
"""

import os
import math
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(all_preds, all_labels, num_classes):
    acc = accuracy_score(all_labels, all_preds)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds,
        average="macro",
        labels=list(range(num_classes)),
        zero_division=0,
    )
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds,
        average="weighted",
        labels=list(range(num_classes)),
        zero_division=0,
    )
    return {
        "accuracy":   round(acc * 100, 1),
        "precision":  round(w_prec * 100, 1),
        "recall":     round(w_rec * 100, 1),
        "f1":         round(macro_f1 * 100, 1),
        "weighted_f1": round(w_f1 * 100, 1),
    }


def evaluate(model, loader, device, num_classes):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            seq_mask = batch["seq_mask"].to(device)

            out = model(input_ids, attention_mask, labels=labels, seq_mask=seq_mask)

            mask_np = seq_mask.cpu().numpy().astype(bool)
            labels_np = labels.cpu().numpy()
            preds = out["predictions"]  # list of lists

            for i, (pred_seq, m) in enumerate(zip(preds, mask_np)):
                lbl_arr = labels_np[i]
                if model.use_crf:
                    # CRF decode already returns only valid-position preds
                    all_preds.extend(pred_seq)
                    all_labels.extend(lbl_arr[m].tolist())
                else:
                    pred_arr = np.array(pred_seq)
                    all_preds.extend(pred_arr[m].tolist())
                    all_labels.extend(lbl_arr[m].tolist())

    return compute_metrics(all_preds, all_labels, num_classes)


def train_model(
    model,
    train_dataset,
    val_dataset,
    device,
    num_classes,
    num_epochs=10,
    batch_size=16,
    lr_encoder=2e-5,
    lr_head=1e-3,
    patience=3,
    class_weights=None,
    seed=42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Separate LR for encoder vs rest
    encoder_params = list(model.encoder.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = AdamW([
        {"params": encoder_params, "lr": lr_encoder},
        {"params": other_params, "lr": lr_head},
    ], weight_decay=1e-2)

    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Inject class weights into cross-entropy (CRF models ignore this — handled by weighting logits)
    if class_weights is not None and not model.use_crf:
        cw = torch.tensor(class_weights, dtype=torch.float, device=device)
        criterion = torch.nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = None

    best_f1 = -1
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            seq_mask = batch["seq_mask"].to(device)

            optimizer.zero_grad()
            out = model(input_ids, attention_mask, labels=labels, seq_mask=seq_mask)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            steps += 1

        avg_loss = total_loss / steps
        val_metrics = evaluate(model, val_loader, device, num_classes)
        history.append({"epoch": epoch + 1, "loss": round(avg_loss, 4), **val_metrics})

        print(
            f"  Epoch {epoch+1:02d} | loss={avg_loss:.4f} | "
            f"acc={val_metrics['accuracy']} prec={val_metrics['precision']} "
            f"rec={val_metrics['recall']} f1={val_metrics['f1']}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return history, best_f1
