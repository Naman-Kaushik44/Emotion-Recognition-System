"""
Emotion flow analysis:
  - Emotion transition matrix
  - Emotion stability score
"""

import numpy as np
from collections import defaultdict
from data_utils import NUM_CLASSES, ID2EMOTION


def compute_transition_matrix(windows):
    """
    Build a (C x C) transition matrix from ground-truth window labels.
    Entry [i, j] = count of consecutive pairs where emotion i is followed by j.
    """
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for w in windows:
        labels = w["labels"]
        for a, b in zip(labels[:-1], labels[1:]):
            matrix[a][b] += 1
    return matrix


def emotion_stability_score(pred_sequences, label_sequences=None):
    """
    Proportion of consecutive utterance pairs that share the same emotion label.
    pred_sequences: list of lists of int
    """
    same, total = 0, 0
    for seq in pred_sequences:
        for a, b in zip(seq[:-1], seq[1:]):
            total += 1
            if a == b:
                same += 1
    return round(same / total, 3) if total > 0 else 0.0


def collect_predictions(model, loader, device):
    """Run model in eval mode, return (pred_seqs, label_seqs) — only valid positions."""
    import torch
    model.eval()
    pred_seqs, label_seqs = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            seq_mask = batch["seq_mask"].to(device)

            out = model(input_ids, attention_mask, seq_mask=seq_mask)
            preds = out["predictions"]
            mask_np = seq_mask.cpu().numpy().astype(bool)
            labels_np = labels.cpu().numpy()

            for i, (pred_seq, m) in enumerate(zip(preds, mask_np)):
                lbl_arr = labels_np[i]
                if model.use_crf:
                    pred_seqs.append(list(pred_seq))
                else:
                    pred_arr = np.array(pred_seq)
                    pred_seqs.append(pred_arr[m].tolist())
                label_seqs.append(lbl_arr[m].tolist())
    return pred_seqs, label_seqs


def print_transition_matrix(matrix):
    labels = [ID2EMOTION[i] for i in range(NUM_CLASSES)]
    header = f"{'':10s}" + "".join(f"{l:10s}" for l in labels)
    print(header)
    for i, row in enumerate(matrix):
        # Normalise row to probabilities
        total = row.sum()
        if total > 0:
            norm = row / total
        else:
            norm = row
        row_str = f"{labels[i]:10s}" + "".join(f"{v:10.3f}" for v in norm)
        print(row_str)
