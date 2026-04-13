"""
evaluate.py
===========
Evaluates a trained model on the test set with detailed metrics:
  - Classification report (per-class P/R/F1)
  - Confusion matrix (printed + saved as image)
  - Macro F1, Weighted F1, Accuracy

Usage:
  python evaluate.py --task intent       # evaluate citation intent model
  python evaluate.py --task sentiment    # evaluate citation sentiment model
"""

import argparse
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
)
import matplotlib
matplotlib.use("Agg")     # non-interactive backend for saving plots
import matplotlib.pyplot as plt
from dataset_loader import load_jsonl, prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Evaluate citation model on test set")
    parser.add_argument(
        "--task", type=str, default="intent",
        choices=["intent", "sentiment"],
        help="Which task to evaluate: 'intent' (3-class) or 'sentiment' (2-class)"
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    # Task-specific configuration
    if args.task == "intent":
        model_dir = "./best_model_intent"
        label_file = "label2id_intent.json"
        label_field = "label"
        plot_title = "Citation Intent — Confusion Matrix"
        plot_file = "confusion_matrix_intent.png"
    else:
        model_dir = "./best_model_sentiment"
        label_file = "label2id_sentiment.json"
        label_field = "label2"
        plot_title = "Citation Sentiment — Confusion Matrix"
        plot_file = "confusion_matrix_sentiment.png"

    print(f"\n{'='*60}")
    print(f"  📊 EVALUATION — Task: {args.task}")
    print(f"{'='*60}")

    # Load label mapping
    with open(label_file, "r") as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}
    label_names = [id2label[i] for i in range(len(id2label))]
    print(f"  Labels: {label_names}")

    # Load model & tokenizer
    print(f"  Loading model from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"  Device: {device}")

    # Load test data
    _, test_ds, _, _, _, _ = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field=label_field
    )

    # Run predictions in batches
    print(f"\n  Running predictions on {len(test_ds)} test samples...")
    all_preds = []
    all_labels = []

    for i in range(0, len(test_ds), args.batch_size):
        batch = test_ds[i:i + args.batch_size]
        texts = batch["text"]
        labels = batch["label"]

        inputs = tokenizer(
            texts, padding=True, truncation=True,
            max_length=args.max_length, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels if isinstance(labels, list) else labels.tolist())

        # Progress
        done = min(i + args.batch_size, len(test_ds))
        print(f"    Processed {done}/{len(test_ds)}", end="\r")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Results ──
    print(f"\n\n{'='*60}")
    print("  📋 CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4
    ))

    acc = accuracy_score(all_labels, all_preds)
    f1_mac = f1_score(all_labels, all_preds, average="macro")
    f1_wt = f1_score(all_labels, all_preds, average="weighted")

    print(f"  Accuracy:    {acc:.4f}")
    print(f"  F1 (macro):  {f1_mac:.4f}")
    print(f"  F1 (weighted): {f1_wt:.4f}")

    # ── Confusion Matrix ──
    print(f"\n{'='*60}")
    print("  📊 CONFUSION MATRIX")
    print(f"{'='*60}")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    # Save plot
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title(plot_title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    print(f"\n  💾 Confusion matrix saved to: {plot_file}")

    print(f"\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
