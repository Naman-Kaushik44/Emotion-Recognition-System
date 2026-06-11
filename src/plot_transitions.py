"""
Generate emotion transition matrix heatmap from MELD test set.
Saves to results/emotion_transition_matrix.pdf and .png
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_utils import load_meld, build_windows, NUM_CLASSES, ID2EMOTION
from analysis import compute_transition_matrix

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ds = load_meld()
test_windows = build_windows(ds["test"])

matrix = compute_transition_matrix(test_windows)

# Row-normalise to transition probabilities
row_sums = matrix.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1
prob_matrix = matrix / row_sums

labels = [ID2EMOTION[i].capitalize() for i in range(NUM_CLASSES)]

fig, ax = plt.subplots(figsize=(8, 6.5))

sns.heatmap(
    prob_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    xticklabels=labels,
    yticklabels=labels,
    linewidths=0.5,
    linecolor="white",
    vmin=0.0,
    vmax=1.0,
    ax=ax,
    cbar_kws={"label": "Transition Probability", "shrink": 0.85},
    annot_kws={"size": 9},
)

ax.set_xlabel("Next Emotion", fontsize=12, labelpad=8)
ax.set_ylabel("Current Emotion", fontsize=12, labelpad=8)
ax.set_title("Emotion Transition Matrix — MELD Test Set", fontsize=13, pad=12)
ax.tick_params(axis="x", rotation=30)
ax.tick_params(axis="y", rotation=0)

plt.tight_layout()

for ext in ["pdf", "png"]:
    path = os.path.join(RESULTS_DIR, f"emotion_transition_matrix.{ext}")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")

plt.close()
print("Done.")
