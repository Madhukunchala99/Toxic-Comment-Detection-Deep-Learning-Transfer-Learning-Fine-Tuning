# Context-Aware Toxic Comment Detection Using Deep Learning, Transfer Learning, and Fine-Tuning

**Author:** Madhu Kunchala

## 1. Project Overview

This project develops and evaluates deep learning and transformer-based
models to classify online comments as Toxic or Non-Toxic using the
Civil Comments dataset.

The project has two phases:

- **Phase 1:** Dataset analysis, preprocessing, and six deep learning models.
- **Phase 2:** Frozen and Fine-Tuned DistilBERT, improvement experiments,
  eight-model comparison, and an interactive inference demonstration.

## 2. Dataset

**Dataset:** Civil Comments  
**Source:** Google Civil Comments dataset, available through Hugging Face.

| Dataset split | Records |
|---|---:|
| Training | 1,804,874 |
| Validation | 95,596 |
| Testing | 95,218 |

Dataset analysis includes:
- Data structure and data types
- Missing, blank, and duplicate values
- Descriptive statistics
- Class imbalance
- Comment text-length analysis
- Dataset split overlap and leakage checks

## 3. Phase 1 — Deep Learning Models

Phase 1 covers dataset loading, exploratory data analysis,
preprocessing, model development, and evaluation.

Six models were developed:

1. Artificial Neural Network (ANN)
2. Convolutional Neural Network (CNN)
3. Gated Recurrent Unit (GRU)
4. Long Short-Term Memory (LSTM)
5. Attention-based BiGRU
6. Improved GRU (256 units)

### Standalone Improved GRU evaluation

The standalone evaluation reported these results at threshold 0.72:

| Metric | Result |
|---|---:|
| Accuracy | 92.98% |
| Precision | 54.06% |
| Recall | 80.22% |
| F1-score | 64.59% |
| PR-AUC | 0.7473 |

The threshold was selected using validation data.

These are the original standalone results. The final eight-model
comparison evaluates all models again on the common test set.

## 4. Phase 2 — Transfer Learning and Fine-Tuning

Phase 2 extends the project using the pretrained
`distilbert-base-uncased` transformer.

Four notebooks document the experiments:

| Notebook | Description |
|---|---|
| `Phase_2_01_Frozen_DistilBERT.ipynb` | Frozen DistilBERT experiment |
| `Phase_2_02_Fine_Tuned_DistilBERT.ipynb` | Full transformer fine-tuning |
| `Phase_2_03_Model_Comparison.ipynb` | Eight-model comparison and improvement experiment |
| `Phase_2_04_Inference_Demo.ipynb` | Interactive comment inference |

### Transformer experimental setup

- Training sample: 200,000 comments
- Validation sample: 20,000 comments
- Stratified sampling random state: 42
- Common test set: 95,218 comments
- Maximum sequence length: 256 tokens
- Batch size: 16

The transformer experiments use stratified samples from the original
training and validation splits.

### Frozen DistilBERT test results

| Metric | Result |
|---|---:|
| Accuracy | 89.72% |
| Precision | 39.35% |
| Recall | 53.03% |
| F1-score | 45.17% |
| PR-AUC | 0.4470 |
| ROC-AUC | 0.8713 |

### Fine-Tuned DistilBERT

The baseline fine-tuning experiment used:
- AdamW optimizer
- Learning rate: 2e-5
- Weighted cross-entropy loss
- FP16 mixed-precision training
- Gradient clipping
- Three epochs

Epoch 2 was selected based on validation PR-AUC.

### Improvement experiment

A separate fine-tuning experiment used a lower learning rate,
warmup scheduling, gradient clipping, and early stopping.

It showed signs of overfitting: training loss decreased while
validation loss increased and validation PR-AUC declined.

The improved experiment was not selected. The original baseline
Fine-Tuned DistilBERT Epoch 2 checkpoint remains the final model.

## 5. Final Eight-Model Test Comparison

All eight models were evaluated on the same untouched test set
of 95,218 comments. Thresholds were selected using validation data.

| Model | Threshold | Accuracy | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fine-Tuned DistilBERT | 0.50 | 94.79% | 67.26% | 67.76% | **67.51%** | 0.7468 | **0.9577** |
| Improved GRU 256 | 0.85 | 94.70% | 66.35% | **68.22%** | 67.27% | **0.7473** | 0.9569 |
| LSTM | 0.85 | 94.60% | 65.30% | 68.98% | 67.09% | 0.7424 | 0.9535 |
| GRU | 0.85 | 94.51% | 64.68% | 68.71% | 66.63% | 0.7415 | 0.9530 |
| Attention-based BiGRU | 0.87 | 94.73% | 67.55% | 65.51% | 66.52% | 0.7377 | 0.9525 |
| CNN | 0.77 | 94.32% | 62.93% | 70.32% | 66.42% | 0.7355 | 0.9559 |
| ANN | 0.69 | 93.77% | 60.92% | 61.33% | 61.12% | 0.6519 | 0.9367 |
| Frozen DistilBERT | 0.60 | 89.72% | 39.35% | 53.03% | 45.17% | 0.4470 | 0.8713 |

### Final model selection

**Selected model: Original Fine-Tuned DistilBERT, Epoch 2**

It achieved:
- Highest F1-score: 0.6751
- Highest accuracy: 0.9479
- Highest ROC-AUC: 0.9577

Improved GRU achieved slightly higher recall and PR-AUC.
Fine-Tuned DistilBERT was selected using the overall model-selection
criteria, not because it led every individual metric.

## 6. Inference Demonstration

The inference notebook loads the selected Fine-Tuned DistilBERT model
and tokenizer and provides:

- A reusable toxicity prediction function
- Toxic and non-toxic probability outputs
- Classification threshold of 0.50
- Custom comment testing
- Misspelling and robustness examples
- Interactive Jupyter interface using ipywidgets

This is an interactive notebook demonstration, not a deployed
public web application.

## 7. Technologies Used

- Python
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- IPython and ipywidgets
- Google Colab and Google Drive
- Git and GitHub

## 8. Repository Structure

```text
Toxic-Comment-Detection-Deep-Learning-Transfer-Learning-Fine-Tuning/
|
|-- README.md
|-- .gitignore
|-- scripts/
|   |-- download_assets.py
|-- artifacts/
|   |-- artifact_manifest.json
|-- phase_1/
|   |-- 01_Dataset_Loading_EDA.ipynb
|   |-- 02_Phase_1_Model_Development.ipynb
|   |-- preprocessing/
|   |-- results/
|-- phase_2/
|   |-- README.md
|   |-- Phase_2_01_Frozen_DistilBERT.ipynb
|   |-- Phase_2_02_Fine_Tuned_DistilBERT.ipynb
|   |-- Phase_2_03_Model_Comparison.ipynb
|   |-- Phase_2_04_Inference_Demo.ipynb

## 10. Limitations

- Subtle, contextual, sarcastic, and ambiguous comments can be misclassified.
- Misspellings and language variations can affect predictions.
- Classification thresholds affect precision and recall.
- DistilBERT experiments use a 200,000-comment training sample.
- Phase 1 and Phase 2 use different validation sample sizes and
  threshold search intervals.

Model predictions should be interpreted with appropriate human judgment.

## 11. Project Status

**Phase 1:** Completed — dataset analysis, preprocessing, six deep learning
models, and evaluation.

**Phase 2:** Completed — Frozen DistilBERT, Fine-Tuned DistilBERT,
improvement experiment, eight-model comparison, and inference demonstration.

**Overall Project Status: COMPLETED**
