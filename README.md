# Deep residual speaker identification

`Speech_Processing_Deep_Learning.ipynb` is the self-contained, executable deep-learning workflow for this repository. It replaces the legacy classical-model experiment with a 23-hidden-linear-layer residual MLP designed for the repository's 60 fixed-length acoustic summary features.

## Verified data and task

- Source: [Kaggle Speaker Recognition Audio Dataset](https://www.kaggle.com/datasets/vjcalling/speaker-recognition-audio-dataset)
- Task: closed-set identification of 50 enrolled speakers.
- Raw data reported by the repository: 2,511 WAV files, about 41.4 hours, 16 kHz and 22.05 kHz, mostly about 60 seconds.
- Included feature splits: 7,028 train rows (original plus three train-only augmentations), 377 validation rows, and 376 held-out test rows.
- Features: 60 utterance-level statistics: MFCC, delta-MFCC, zero-crossing rate, RMS, spectral centroid, and spectral rolloff.

The raw WAV files are not committed, but the verified feature CSVs are committed under `Preprocessing/`, so the complete model training and evaluation path runs without downloading the audio dataset. Optional raw-audio reconstruction cells preserve the repository's preprocessing and feature extraction logic.

## Verified execution result

The delivered notebook was executed end to end on CPU with seed 42. Early stopping ended after 23 epochs; the validation-selected checkpoint is epoch 8 (validation macro-F1 0.9954). On the untouched 376-row test split it achieved:

- Accuracy: 0.9734 (366/376 correct)
- Macro F1: 0.9815
- Weighted F1: 0.9719
- Macro one-vs-rest ROC-AUC: 0.9963

These values are read from `deep_learning_outputs/evaluation_metrics.json`; rerunning may produce small platform-dependent numerical differences.

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements_deep_learning.txt
jupyter lab Speech_Processing_Deep_Learning.ipynb
```

Open the notebook from the repository root and use **Restart Kernel and Run All**. The notebook automatically selects CUDA when available and otherwise uses CPU. Random seeds, deterministic settings, train-only preprocessing, early stopping, gradient clipping, AdamW, a cosine learning-rate schedule, and checkpoint selection by validation macro-F1 are included.

## Optional raw dataset

To reproduce preprocessing from WAV files, install the optional packages at the bottom of `requirements_deep_learning.txt`, configure Kaggle credentials, and download:

```bash
kaggle datasets download -d vjcalling/speaker-recognition-audio-dataset -p data --unzip
```

Set `SPEECH_DATASET_ROOT` to the extracted directory if it is not under `data/50_speakers_audio_data`. Raw-audio cells validate paths and skip safely when files are absent; they do not invent local paths.

## Generated artifacts

- `best_model.pth`: best validation-macro-F1 checkpoint, including preprocessing statistics and label mapping.
- `deep_learning_outputs/training_history.csv` and `.json`.
- `deep_learning_outputs/evaluation_metrics.json`.
- `deep_learning_outputs/classification_report.csv`.
- `deep_learning_outputs/test_predictions.csv`.
- `deep_learning_outputs/layer_summary.csv`.
- `deep_learning_outputs/*.png`: EDA, architecture, training, ROC, confusion-matrix, per-class, and error-analysis figures.

All reported test metrics and diagrams are generated from the restored best checkpoint on the untouched repository test split. No result is hard-coded.
