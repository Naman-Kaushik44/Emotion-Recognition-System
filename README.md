# Context-Aware Emotion Recognition on MELD

This repository contains a compact research implementation for conversational emotion recognition on the MELD dataset. The project compares a plain RoBERTa baseline against a context-aware model that adds dialogue-level sequence modeling and temporal decoding.

The core idea is simple: emotion in conversation is easier to classify when each utterance is interpreted in context rather than in isolation.

## What is in this repo

- A `RoBERTa` baseline for utterance-level emotion classification
- A proposed `RoBERTa + BiGRU + self-attention + CRF` model
- An ablation without CRF
- Training, evaluation, and analysis scripts
- Precomputed experiment outputs in `results/`
- MELD CSV splits in `data/`

## Model summary

The proposed model is implemented in [src/model.py](src/model.py).

Pipeline:

1. Each utterance is encoded with `roberta-base`
2. Utterance representations inside a dialogue window are passed through a bidirectional `GRU`
3. Multi-head self-attention refines contextual interactions between turns
4. A `CRF` models label dependencies across the utterance sequence

The baseline disables the context module and predicts each utterance directly from RoBERTa features.

## Dataset

This project uses the `MELD` emotion recognition dataset with the CSV files already included in [data](data):

- `train_sent_emo.csv`
- `dev_sent_emo.csv`
- `test_sent_emo.csv`

Supported emotion labels:

- `neutral`
- `surprise`
- `fear`
- `sadness`
- `joy`
- `disgust`
- `anger`

Utterances are grouped by dialogue and split into fixed windows of size `10` in [src/data_utils.py](src/data_utils.py).

## Repository structure

```text
.
├── data/                   # MELD CSV splits
├── results/                # Saved metrics and transition plots
├── src/
│   ├── analysis.py         # Transition/stability analysis
│   ├── data_utils.py       # Data loading and preprocessing
│   ├── dataset.py          # PyTorch dataset for dialogue windows
│   ├── model.py            # Baseline and proposed architectures
│   ├── per_class_metrics.py
│   ├── plot_transitions.py
│   ├── run_experiments.py  # Main experiment entrypoint
│   └── train.py            # Training and evaluation loops
└── README.md
```

## Requirements

There is no pinned `requirements.txt` in the repo yet, so install the libraries used by the code:

```bash
pip install torch transformers scikit-learn pandas numpy imbalanced-learn matplotlib seaborn TorchCRF
```

If you are running on GPU, install the CUDA-compatible PyTorch build for your system from the official PyTorch installer.

## How to run

From the repository root:

```bash
python src/run_experiments.py
```

This script:

- loads the MELD splits
- builds dialogue windows
- trains multiple variants across seeds
- evaluates on the test set
- computes emotion stability scores
- writes aggregate metrics to `results/results.json`

### Additional scripts

Generate the transition matrix figure:

```bash
python src/plot_transitions.py
```

Generate per-class metrics:

```bash
python src/per_class_metrics.py
```

## Current results

The repository already includes outputs in [results/results.json](results/results.json) and [results/per_class.json](results/per_class.json).

### Aggregate test metrics

| System | Accuracy | Precision | Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| MELD Baseline | 58.3 ± 0.5 | 63.2 ± 0.4 | 58.3 ± 0.5 | 45.3 ± 0.1 | 59.8 ± 0.0 |
| MELD Proposed | 62.7 ± 0.2 | 62.1 ± 0.3 | 62.7 ± 0.2 | 44.0 ± 1.1 | 62.0 ± 0.1 |
| MELD Ablation (no CRF) | 56.7 ± 2.1 | 62.0 ± 0.1 | 56.7 ± 2.1 | 43.4 ± 1.1 | 58.2 ± 1.5 |

### Stability scores

- Baseline: `0.32`
- Proposed: `0.44`
- Ground truth: `0.417`

The proposed model improves overall accuracy and weighted F1, and it also produces more temporally consistent predictions.

## Notes and caveats

- `src/run_experiments.py` and `src/per_class_metrics.py` currently set `CUDA_VISIBLE_DEVICES=7`. If your machine does not expose GPU `7`, change or remove that line before training.
- `src/per_class_metrics.py` currently forces `torch.device("cuda")`, so it expects a CUDA-capable environment.
- RoBERTa weights are downloaded from Hugging Face on first use.
- There is no checkpoint saving pipeline in the current repo; evaluation is done directly after training.

## Outputs

Saved artifacts include:

- [results/results.json](results/results.json): aggregate metrics
- [results/per_class.json](results/per_class.json): class-wise precision/recall/F1
- [results/emotion_transition_matrix.png](results/emotion_transition_matrix.png)
- [results/emotion_transition_matrix.pdf](results/emotion_transition_matrix.pdf)

## Possible next cleanup

The project would benefit from:

- a pinned `requirements.txt`
- configurable training arguments via CLI
- optional CPU fallback in all scripts
- saved checkpoints and reproducible experiment logs

## Citation

If this repository backs a paper or report, add the citation here once the final manuscript metadata is available.
