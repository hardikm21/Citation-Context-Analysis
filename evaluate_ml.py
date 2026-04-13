"""
evaluate_ml.py
==============
Evaluates the trained ML Citation Intent model on the test set.
Produces a Classification Report and saves a Confusion Matrix plot.

Usage:
  python evaluate_ml.py
"""

import json
import joblib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset_loader import prepare_dataset

def main():
    print(f"\n{'='*60}")
    print(f"  📊 ML EVALUATION — Citation Intent")
    print(f"{'='*60}")

    model_file = "ml_model_intent_model.joblib"
    vec_file = "ml_model_intent_vectorizer.joblib"
    label_file = "label2id_intent_ml.json"
    plot_file = "confusion_matrix_intent_ml.png"

    with open(label_file, "r") as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}
    label_names = [id2label[i] for i in range(len(id2label))]

    print("  Loading test data...")
    _, test_ds, _, _, _, _ = prepare_dataset("train.jsonl", "test.jsonl", "dev.jsonl", label_field="label")
    X_test = [item["text"] for item in test_ds]
    y_test = [item["label"] for item in test_ds]

    print("  Loading models from disk...")
    vectorizer = joblib.load(vec_file)
    model = joblib.load(model_file)

    print("\n  Running predictions...")
    preds = model.predict(vectorizer.transform(X_test))

    print(f"\n\n{'='*60}")
    print("  📋 CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(y_test, preds, target_names=label_names, digits=4))

    print(f"  Accuracy:    {accuracy_score(y_test, preds):.4f}")
    print(f"  F1 (macro):  {f1_score(y_test, preds, average='macro'):.4f}")

    print(f"\n{'='*60}")
    print("  📊 CONFUSION MATRIX")
    print(f"{'='*60}")
    cm = confusion_matrix(y_test, preds)
    print(cm)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title("Citation Intent (ML) — Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    print(f"\n  💾 Confusion matrix saved to: {plot_file}")
    print(f"\n✅ ML Evaluation complete!")

if __name__ == "__main__":
    main()
