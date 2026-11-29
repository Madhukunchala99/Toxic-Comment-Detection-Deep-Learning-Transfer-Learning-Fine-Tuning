# Context-Aware Toxic Comment Detection Using Deep Learning

## Project Overview
A deep learning project to classify comments as toxic or non-toxic using the Civil Comments dataset.

## Dataset
Source: Google Civil Comments (Hugging Face)

- Training: 1,804,874 records
- Validation: 95,596 records
- Testing: 95,218 records
- Binary classification threshold: 0.5

## Phase 1 – Models Developed
1. Artificial Neural Network (ANN)
2. Convolutional Neural Network (CNN)
3. Gated Recurrent Unit (GRU)
4. Long Short-Term Memory (LSTM)
5. Attention-based BiGRU
6. Improved GRU (256 units)

## Best Model – Improved GRU

Test results at threshold 0.72:

- Accuracy: 92.98%
- Precision: 54.06%
- Recall: 80.22%
- F1-score: 64.59%
- PR-AUC: 0.7473

The threshold was selected using validation data.

## Technologies
- Python
- TensorFlow / Keras
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Google Colab

## Project Structure
- data/raw/
- data/cleaned/
- artifacts/models/
- phase_1/preprocessing/
- phase_1/results/training_histories/
- scripts/

## Reproducibility
Large datasets and trained models are excluded from Git.
The asset download script uses Google Drive access in Google Colab.

## Project Status
Phase 1: Dataset analysis, preprocessing, model development and evaluation.

Phase 2: Pending.
