"""
Data loading and preprocessing for MELD dataset.
Downloads from HuggingFace, applies windowing and SMOTE oversampling.
"""

import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from collections import Counter

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

EMOTION2ID = {
    "neutral": 0,
    "surprise": 1,
    "fear": 2,
    "sadness": 3,
    "joy": 4,
    "disgust": 5,
    "anger": 6,
}
ID2EMOTION = {v: k for k, v in EMOTION2ID.items()}
NUM_CLASSES = len(EMOTION2ID)
WINDOW_SIZE = 10


def load_meld():
    """Load MELD CSVs into train/val/test lists of dicts."""
    splits = {}
    for name, fname in [("train", "train_sent_emo.csv"),
                        ("validation", "dev_sent_emo.csv"),
                        ("test", "test_sent_emo.csv")]:
        path = os.path.join(DATA_DIR, fname)
        df = pd.read_csv(path)
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "utterance": str(r["Utterance"]),
                "emotion": r["Emotion"].lower(),
                "dialogue_id": int(r["Dialogue_ID"]),
                "utterance_id": int(r["Utterance_ID"]),
            })
        splits[name] = rows
        print(f"  Loaded {name}: {len(rows)} utterances")
    return splits


def build_windows(split_data, window_size=WINDOW_SIZE):
    """Group utterances by dialogue and split into fixed-size windows."""
    dialogues = {}
    for row in split_data:
        did = row["dialogue_id"]
        if did not in dialogues:
            dialogues[did] = []
        dialogues[did].append(row)

    windows = []
    for did, turns in dialogues.items():
        turns = sorted(turns, key=lambda x: x["utterance_id"])
        for start in range(0, len(turns), window_size):
            chunk = turns[start: start + window_size]
            texts = [t["utterance"] for t in chunk]
            labels = [EMOTION2ID[t["emotion"]] for t in chunk]
            windows.append({
                "utterances": texts,
                "labels": labels,
                "dialogue_id": did,
                "length": len(chunk),
            })
    return windows


def apply_smote_to_features(features, labels, random_state=42):
    """SMOTE oversampling at feature level for minority emotion classes."""
    counts = Counter(labels)
    min_count = min(counts.values())
    if min_count < 2 or len(counts) < 2:
        return features, labels
    k = min(5, min_count - 1)
    if k < 1:
        return features, labels
    smote = SMOTE(random_state=random_state, k_neighbors=k)
    try:
        return smote.fit_resample(features, labels)
    except Exception:
        return features, labels


def get_class_weights(labels, num_classes=NUM_CLASSES):
    """Inverse-frequency weights for weighted cross-entropy loss."""
    counts = Counter(labels)
    total = sum(counts.values())
    return [total / (num_classes * counts.get(i, 1)) for i in range(num_classes)]
