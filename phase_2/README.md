# Phase 2 — Transfer Learning, Fine-Tuning and Inference

**Author:** Madhu Kunchala

## 1. Overview

Phase 2 extends the Phase 1 toxic comment classification project using
the pretrained DistilBERT transformer model.

The phase includes:
- Frozen DistilBERT
- Fine-Tuned DistilBERT
- An improved fine-tuning experiment
- Eight-model comparative evaluation
- Interactive notebook-based inference demonstration

## 2. Dataset and Experimental Setup

Dataset: Civil Comments (Google / Hugging Face).

| Dataset split | Records |
|---|---:|
| Original training | 1,804,874 |
| Original validation | 95,596 |
| Common test set | 95,218 |
| DistilBERT training sample | 200,000 |
| DistilBERT validation sample | 20,000 |

The transformer training and validation samples were stratified using
random state 42.

Model: `distilbert-base-uncased`

Maximum sequence length: 256 tokens  
Batch size: 16

All eight models were evaluated on the same untouched test set.
Classification thresholds were selected using validation data.

## 3. Notebooks

| Notebook | Purpose |
|---|---|
| `Phase_2_01_Frozen_DistilBERT.ipynb` | Frozen transformer experiment |
| `Phase_2_02_Fine_Tuned_DistilBERT.ipynb` | Full DistilBERT fine-tuning |
| `Phase_2_03_Model_Comparison.ipynb` | Model comparison and improvement experiment |
| `Phase_2_04_Inference_Demo.ipynb` | New-comment prediction and interactive demo |

## 4. Frozen DistilBERT Results

| Metric | Test result |
|---|---:|
| Accuracy | 0.8972 |
| Precision | 0.3935 |
| Recall | 0.5303 |
| F1-score | 0.4517 |
| PR-AUC | 0.4470 |
| ROC-AUC | 0.8713 |

Best validation threshold: 0.60.

## 5. Fine-Tuned DistilBERT

The baseline experiment used:
- AdamW optimizer
- Learning rate: 2e-5
- Weighted cross-entropy loss
- FP16 mixed precision
- Gradient clipping
- Three epochs
- Maximum sequence length: 256

Validation PR-AUC:

| Epoch | Validation PR-AUC |
|---|---:|
| 1 | 0.74109 |
| 2 | 0.74425 |
| 3 | 0.72766 |

The original Epoch 2 checkpoint was selected.

## 6. Eight-Model Test Comparison

| Model | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-Tuned DistilBERT | 0.50 | 0.9479 | 0.6726 | 0.6776 | **0.6751** | 0.7468 | **0.9577** |
| Improved GRU 256 | 0.85 | 0.9470 | 0.6635 | **0.6822** | 0.6727 | **0.7473** | 0.9569 |
| LSTM | 0.85 | 0.9460 | 0.6530 | 0.6898 | 0.6709 | 0.7424 | 0.9535 |
| GRU | 0.85 | 0.9451 | 0.6468 | 0.6871 | 0.6663 | 0.7415 | 0.9530 |
| Attention-based BiGRU | 0.87 | 0.9473 | 0.6755 | 0.6551 | 0.6652 | 0.7377 | 0.9525 |
| CNN | 0.77 | 0.9432 | 0.6293 | 0.7032 | 0.6642 | 0.7355 | 0.9559 |
| ANN | 0.69 | 0.9377 | 0.6092 | 0.6133 | 0.6112 | 0.6519 | 0.9367 |
| Frozen DistilBERT | 0.60 | 0.8972 | 0.3935 | 0.5303 | 0.4517 | 0.4470 | 0.8713 |

## 7. Improvement Experiment

A separate fine-tuning experiment used a lower learning rate of 1e-5,
warmup scheduling, gradient clipping, and early stopping.

The experiment showed signs of overfitting: training loss decreased
while validation loss increased and validation PR-AUC declined.

Its best validation PR-AUC was approximately 0.7410, below the original
baseline's 0.74425.

Therefore, the improved experiment was not selected. The original
Fine-Tuned DistilBERT Epoch 2 checkpoint remains the final model.

## 8. Final Model Selection

**Selected model: Original Fine-Tuned DistilBERT, Epoch 2**

| Metric | Test result |
|---|---:|
| Threshold | 0.50 |
| Accuracy | 0.947930 |
| Precision | 0.672630 |
| Recall | 0.677585 |
| F1-score | 0.675098 |
| PR-AUC | 0.746831 |
| ROC-AUC | 0.957682 |

It achieved the highest F1-score, accuracy, and ROC-AUC among the eight
evaluated models. Improved GRU achieved slightly higher recall and PR-AUC.

## 9. Inference Demonstration

The inference notebook loads the selected Fine-Tuned DistilBERT model
and tokenizer.

It provides:
- A reusable comment prediction function
- Toxic and non-toxic probability outputs
- Classification using threshold 0.50
- Custom comment testing
- Misspelling and robustness examples
- Threshold demonstration
- Probability verification
- Interactive Jupyter interface using ipywidgets

This is a notebook-based interactive demonstration, not a deployed
public web application.

## 10. Important Artifacts

The Google Drive Phase 2 directory stores:

- Frozen and fine-tuned model files
- Training checkpoints
- Training history JSON files
- Test probability arrays
- Model comparison and threshold CSV files
- Confusion matrix visualizations
- Precision-recall curves
- Final model selection summary

Large model files and generated results are maintained separately
from the GitHub notebook repository.

## 11. Limitations

- Subtle, contextual, sarcastic, or ambiguous comments may be misclassified.
- Misspellings and language variations can affect predictions.
- Threshold choice affects precision and recall.
- DistilBERT training used a 200,000-comment sample.
- Phase 1 and Phase 2 validation procedures used different sample sizes
  and threshold search intervals.

Predictions should be interpreted with appropriate human judgment.

## 12. Phase 2 Status

**Completed:** Frozen DistilBERT, Fine-Tuned DistilBERT, improvement
experiment, eight-model comparison, final model selection, and
interactive inference demonstration.

## 12. Phase 2 Status

**Phase 2: COMPLETED**

Frozen DistilBERT, Fine-Tuned DistilBERT, the improvement experiment,
eight-model comparison, final model selection, and interactive
inference demonstration are completed.
