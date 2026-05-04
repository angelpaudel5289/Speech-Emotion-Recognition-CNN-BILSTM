# Speech Emotion Recognition
Team: **AngelP-JohnnyZ-EvanS**

This repository contains our PyTorch solution for the CSE 5526 Speech Emotion
Recognition challenge. The model predicts one of six emotions from each audio
clip: `anger`, `disgust`, `fear`, `happy`, `neutral`, or `sad`.

## Approach

Our final model uses log-Mel spectrogram inputs with a CNN front-end,
bidirectional LSTM sequence modeling, temporal attention, and an MLP classifier.
Compared with the baseline LSTM, the CNN captures local spectral-temporal
patterns before the BiLSTM and attention layers summarize the full utterance.

Main files:
- `dataloader.py`: audio loading, Mel-spectrogram extraction, normalization, and SpecAugment
- `model.py`: CNN + BiLSTM + attention SER model
- `train.py`: training loop and checkpointing
- `test.py`: evaluation, F1 reporting, and submission CSV generation

## Setup

Install dependencies:
```bash
pip install torch torchaudio scikit-learn pandas matplotlib wandb tqdm
```

Place the dataset in the project root:
```text
dataset/
  train/
    audio/
    train_labels.csv
  test/
    audio/
    test_labels.csv
```

## Evaluate
```bash
python test.py \
  --test_dir dataset/test \
  --results_dir results \
  --team_name "AngelP-JohnnyZ-EvanS"
```

This will:
- Load `best_model.pt` and `norm_stats.pt` from `results/AngelP-JohnnyZ-EvanS/`
- Print weighted F1 and per-class F1 to stdout
- Write the submission CSV to `results/AngelP-JohnnyZ-EvanS/AngelP-JohnnyZ-EvanS.csv`

The submission CSV has exactly two columns:
```text
clip_id,predicted_emotion
clip_000001,anger
clip_000002,happy
...
```