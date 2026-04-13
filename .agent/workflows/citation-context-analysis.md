---
description: Complete workflow for the Citation Context Analysis NLP project — Fast ML variant
---

# Citation Context Analysis — ML Project Workflow

## Overview

This project classifies **citation intent** using the ACL-ARC / SciCite dataset via extremely fast `scikit-learn` Machine Learning methodologies.
- **Task**: Citation intent — 3 classes: `background`, `method`, `result`

---

## Phase 1: Data Understanding

**Key Facts — Intent Labels:**
| Split | Records | background | method | result |
|-------|---------|-----------|--------|--------|
| Train | 8,243   | 58.7%     | 27.8%  | 13.5%  |
| Test  | 1,861   | 53.6%     | 32.5%  | 13.9%  |

- Dataset is **imbalanced** — `background` dominates. Mathematical class weights are required during training to punish majority-class bias.

---

## Phase 2: Execution

The execution is straightforward via three scripts working natively on TF-IDF vectors and `.joblib` binary formats.

```bash
# 1. Train champion model
python train_ml.py
```
> Evaluates Logistic Regression vs Linear SVM via `GridSearchCV` dynamically against a 10,000 parameter TF-IDF vector matrix. Automatically selects Champion.

```bash
# 2. Evaluate mathematically & visually
python evaluate_ml.py
```
> Drops a Classification Report in terminal and generates a PNG image for the Confusion Matrix based on test data.

```bash
# 3. Predict Custom Citations
python predict_ml.py
```
> REPL interactive shell. Drop in citation strings to test probability metrics manually.

---

## File Structure

```
nlp_project/
├── train.jsonl                   # Training data
├── test.jsonl                    # Test data
├── dev.jsonl                     # Dev/validation data
├── dataset_loader.py             # Data loading, weighting & preprocessing
├── train_ml.py                   # Automatic GridSearch trainer
├── evaluate_ml.py                # Visual & Mathematical Test-Set Eval
├── predict_ml.py                 # Interactive Inference Script
├── label2id_intent_ml.json       # Auto-generated label mapping
├── requirements.txt              # Dependencies
├── ml_model_intent*.joblib       # Auto-generated model payloads
└── .agent/workflows/
    └── citation-context-analysis.md  # This workflow
```
