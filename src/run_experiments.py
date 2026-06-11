"""
Main experiment script.
Trains:
  1. Baseline   (RoBERTa only, no context, no CRF)
  2. Proposed   (RoBERTa + BiGRU + attention + CRF)
  3. Ablation A (no CRF — softmax instead)
  4. Ablation B (no attention)

Each with 2 seeds; reports mean ± std over seeds.
All runs confined to CUDA device 7.
"""

import os
import sys
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import RobertaTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "7"

sys.path.insert(0, os.path.dirname(__file__))

from data_utils import load_meld, build_windows, get_class_weights, NUM_CLASSES
from dataset import MELDWindowDataset
from model import ContextAwareERC
from train import train_model, evaluate
from analysis import (
    compute_transition_matrix,
    emotion_stability_score,
    collect_predictions,
    print_transition_matrix,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

ROBERTA_NAME = "roberta-base"
BATCH_SIZE = 16
NUM_EPOCHS = 20       # Paper used 30; 20 gives good convergence
PATIENCE = 4
SEEDS = [42, 123]     # 2 seeds for stability; paper used 5


def run_variant(name, use_context, use_crf, train_ds, val_ds, test_ds, device, class_weights):
    print(f"\n{'='*60}")
    print(f"  Variant: {name}")
    print(f"{'='*60}")

    all_metrics = []
    for seed in SEEDS:
        print(f"\n  -- Seed {seed} --")
        model = ContextAwareERC(
            num_classes=NUM_CLASSES,
            roberta_name=ROBERTA_NAME,
            use_context=use_context,
            use_crf=use_crf,
        ).to(device)
        model.class_weights = torch.tensor(class_weights, dtype=torch.float)

        history, best_val_f1 = train_model(
            model=model,
            train_dataset=train_ds,
            val_dataset=val_ds,
            device=device,
            num_classes=NUM_CLASSES,
            num_epochs=NUM_EPOCHS,
            batch_size=BATCH_SIZE,
            patience=PATIENCE,
            class_weights=class_weights,
            seed=seed,
        )

        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        test_metrics = evaluate(model, test_loader, device, NUM_CLASSES)
        print(f"  TEST -> {test_metrics}")
        all_metrics.append(test_metrics)

        # Save last model for analysis
        if seed == SEEDS[-1]:
            last_model = model
            last_test_loader = test_loader

    # Aggregate over seeds
    agg = {}
    for key in ["accuracy", "precision", "recall", "f1", "weighted_f1"]:
        vals = [m[key] for m in all_metrics]
        agg[key] = {"mean": round(np.mean(vals), 1), "std": round(np.std(vals), 1)}
    print(f"\n  AGGREGATE ({len(SEEDS)} seeds): {agg}")
    return agg, last_model, last_test_loader


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------ #
    #  Load data
    # ------------------------------------------------------------------ #
    print("Loading MELD from CSV files...")
    ds = load_meld()

    train_windows = build_windows(ds["train"])
    val_windows   = build_windows(ds["validation"])
    test_windows  = build_windows(ds["test"])

    print(f"\nWindows — train: {len(train_windows)}, val: {len(val_windows)}, test: {len(test_windows)}")

    # Class weights from training labels
    all_train_labels = [l for w in train_windows for l in w["labels"]]
    class_weights = get_class_weights(all_train_labels, NUM_CLASSES)
    print(f"Class weights: {[round(w, 2) for w in class_weights]}")

    tokenizer = RobertaTokenizer.from_pretrained(ROBERTA_NAME)

    train_ds = MELDWindowDataset(train_windows, tokenizer)
    val_ds   = MELDWindowDataset(val_windows,   tokenizer)
    test_ds  = MELDWindowDataset(test_windows,  tokenizer)

    # ------------------------------------------------------------------ #
    #  Emotion transition matrix (ground truth)
    # ------------------------------------------------------------------ #
    print("\n--- Ground-truth Emotion Transition Matrix (MELD test) ---")
    gt_matrix = compute_transition_matrix(test_windows)
    print_transition_matrix(gt_matrix)

    gt_stability = emotion_stability_score([w["labels"] for w in test_windows])
    print(f"\nGround-truth stability score: {gt_stability}")

    # ------------------------------------------------------------------ #
    #  Run experiments
    # ------------------------------------------------------------------ #
    results = {}

    baseline_agg, baseline_model, baseline_loader = run_variant(
        name="Baseline (RoBERTa only)",
        use_context=False, use_crf=False,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        device=device, class_weights=class_weights,
    )
    results["MELD Baseline"] = baseline_agg

    proposed_agg, proposed_model, proposed_loader = run_variant(
        name="Proposed (RoBERTa + BiGRU + Attn + CRF)",
        use_context=True, use_crf=True,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        device=device, class_weights=class_weights,
    )
    results["MELD Proposed"] = proposed_agg

    # Ablation A: no CRF
    no_crf_agg, _, _ = run_variant(
        name="Ablation: no CRF (softmax)",
        use_context=True, use_crf=False,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        device=device, class_weights=class_weights,
    )
    results["MELD Ablation (no CRF)"] = no_crf_agg

    # ------------------------------------------------------------------ #
    #  Stability scores
    # ------------------------------------------------------------------ #
    print("\n--- Stability Scores ---")
    base_preds, _ = collect_predictions(baseline_model, baseline_loader, device)
    prop_preds, _  = collect_predictions(proposed_model, proposed_loader, device)

    base_stab = emotion_stability_score(base_preds)
    prop_stab = emotion_stability_score(prop_preds)
    print(f"Baseline stability:  {base_stab}")
    print(f"Proposed stability:  {prop_stab}")
    print(f"Ground-truth:        {gt_stability}")

    results["stability"] = {
        "baseline": base_stab,
        "proposed": prop_stab,
        "ground_truth": gt_stability,
    }

    # ------------------------------------------------------------------ #
    #  Save results
    # ------------------------------------------------------------------ #
    out_path = os.path.join(RESULTS_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Pretty table
    print("\n" + "="*60)
    print("FINAL RESULTS TABLE")
    print("="*60)
    header = f"{'System':<30} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'MacroF1':>10} {'WtdF1':>8}"
    print(header)
    print("-"*70)
    for system, agg in results.items():
        if system == "stability":
            continue
        row = (
            f"{system:<30}"
            f"  {agg['accuracy']['mean']:>5.1f}±{agg['accuracy']['std']:<3.1f}"
            f"  {agg['precision']['mean']:>5.1f}±{agg['precision']['std']:<3.1f}"
            f"  {agg['recall']['mean']:>5.1f}±{agg['recall']['std']:<3.1f}"
            f"  {agg['f1']['mean']:>5.1f}±{agg['f1']['std']:<3.1f}"
            f"  {agg['weighted_f1']['mean']:>5.1f}±{agg['weighted_f1']['std']:<3.1f}"
        )
        print(row)
    print("="*70)


if __name__ == "__main__":
    main()
