# Emotion Recognition Demo

This project trains and serves emotion recognition models for dialogue utterances using the DailyDialog dataset. It includes:

- A baseline BERT classifier that predicts emotion from the current utterance only
- A context-aware BERT + BiGRU + attention model that uses previous dialogue turns
- Training and evaluation scripts
- A Flask API and browser demo for interactive inference

The label set contains 7 classes:

`no emotion`, `anger`, `disgust`, `fear`, `happiness`, `sadness`, `surprise`

## Project Structure

```text
emotion_demo/
|-- dataset.py              # Dataset loading, preprocessing, dataloaders
|-- model.py                # Baseline and context-aware model definitions
|-- train.py                # Training entry point
|-- evaluate.py             # Evaluation, plots, comparison, demo utilities
|-- predict_demo.py         # CLI inference demo for the context-aware model
|-- server.py               # Flask API + static web app server
|-- start_demo.sh           # Demo launcher script
|-- checkpoints/            # Saved checkpoints, histories, result JSON files
|-- results/                # Evaluation plots
|-- static/
|   `-- index.html          # Frontend for the live demo
`-- scratch/
    `-- analyze_dataset.py  # One-off analysis script
```

## Model Overview

### Baseline model

- Encoder: `bert-base-uncased`
- Input: current utterance only
- Head: MLP classifier on top of the BERT CLS embedding

### Context-aware model

- Encoder: shared `bert-base-uncased`
- Dialogue encoder: bidirectional GRU
- Aggregation: attention pooling over context states
- Input: current utterance plus a configurable window of previous utterances
- Extra training signal: temporal consistency loss

## Dataset

The code loads the DailyDialog emotion dataset through Hugging Face `datasets` using the `silicone / dyda_e` configuration. The dataset is flattened, regrouped into conversations, remapped into the project's 7-label order, cleaned, and then converted into training samples.

Important defaults from the code:

- Context window: `3`
- Max sequence length: `128`
- Backbone model: `bert-base-uncased`

## Requirements

Install Python 3.10+ and the main dependencies used by the scripts:

```bash
pip install torch transformers datasets scikit-learn matplotlib seaborn flask
```

If you want GPU training, install the CUDA-enabled build of PyTorch that matches your system.

## Training

The training script supports both modes.

### Train the baseline model

```bash
python train.py --mode baseline --epochs 5 --batch_size 32
```

### Train the context-aware model

```bash
python train.py --mode context --epochs 10 --batch_size 16
```

### Fast debug run

```bash
python train.py --mode context --epochs 1 --batch_size 4 --max_samples 200
```

### Useful training options

- `--mode`: `baseline` or `context`
- `--epochs`
- `--batch_size`
- `--lr`
- `--freeze_layers`
- `--gru_hidden`
- `--gru_layers`
- `--dropout_rate`
- `--context_window`
- `--max_seq_len`
- `--tc_alpha`
- `--patience`
- `--max_samples`
- `--undersample_no_emotion`
- `--emotion_focused_only`

Training outputs are saved in `checkpoints/`:

- `best_baseline_model.pt`
- `best_context_model.pt`
- `history_baseline.json`
- `history_context.json`
- `results_baseline.json`
- `results_context.json`

If a matching checkpoint already exists, `train.py` resumes from it for further fine-tuning.

## Evaluation

Run full evaluation on any saved checkpoints:

```bash
python evaluate.py --checkpoint_dir checkpoints --save_dir results
```

This script can:

- Evaluate baseline and context-aware checkpoints
- Print classification reports
- Save confusion matrices
- Save a side-by-side comparison chart
- Run a held-out conversation demo
- Run a custom dialogue demo

### Evaluation examples

```bash
python evaluate.py --checkpoint_dir checkpoints --save_dir results --run_demo
```

```bash
python evaluate.py --checkpoint_dir checkpoints --demo_dialogue "I got the job!|I can't believe it|This is the best day ever"
```

Generated artifacts usually include:

- `results/confusion_matrix_baseline.png`
- `results/confusion_matrix_context.png`
- `results/model_comparison.png`
- `results/emotion_flow.png`

## Interactive Inference

### CLI demo

Run the standalone context-aware prediction demo:

```bash
python predict_demo.py
```

It loads `checkpoints/best_context_model.pt` and keeps a rolling dialogue history while you type.

### Web demo

Start the Flask server directly:

```bash
python server.py --checkpoint_dir checkpoints --port 5000
```

Or use the launcher script:

```bash
bash start_demo.sh
```

Then open:

```text
http://localhost:5000
```

The web UI supports:

- Switching between baseline and context-aware models
- Multi-turn dialogue context
- Confidence and class probability display
- Quick example utterances
- Session-level statistics

## API

### `GET /status`

Returns loaded models, device information, label names, and context window settings.

Example response:

```json
{
  "available_models": ["baseline", "context"],
  "device": "cpu",
  "emotion_labels": [
    "no emotion",
    "anger",
    "disgust",
    "fear",
    "happiness",
    "sadness",
    "surprise"
  ],
  "context_window": {
    "baseline": 3,
    "context": 3
  }
}
```

### `POST /predict`

Request body:

```json
{
  "utterance": "I got the job!",
  "context": ["How did it go?", "They called me this morning"],
  "model": "context"
}
```

Example response:

```json
{
  "emotion": "happiness",
  "confidence": 0.9123,
  "probabilities": {
    "no emotion": 0.031,
    "anger": 0.008,
    "disgust": 0.003,
    "fear": 0.004,
    "happiness": 0.912,
    "sadness": 0.018,
    "surprise": 0.024
  },
  "model_used": "context"
}
```

## Saved Results In This Repository

The repository already includes trained artifacts and plots under `checkpoints/` and `results/`. Based on the saved JSON files:

- Baseline test accuracy: `0.6844`
- Baseline test macro F1: `0.4073`
- Context test accuracy: `0.7544`
- Context test macro F1: `0.4022`

These numbers come from the currently saved checkpoint result files and may change if you retrain the models.

## Troubleshooting

### No checkpoints found

Train the models first:

```bash
python train.py --mode baseline
python train.py --mode context
```

### The UI says the server is offline

Make sure the Flask server is running:

```bash
python server.py --checkpoint_dir checkpoints --port 5000
```

### CUDA or GPU issues

Use CPU by installing the CPU build of PyTorch, or adjust your local CUDA/PyTorch installation so they match.

### First run is slow

The first training or inference run may take extra time because Hugging Face models and datasets need to be downloaded and cached locally.

## Notes

- Text is normalized to lowercase and cleaned before tokenization.
- Neutral utterances can be undersampled during training with `--undersample_no_emotion`.
- The context model uses previous utterances only; it does not use future turns.
