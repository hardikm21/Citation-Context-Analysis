"""
train_bert.py
=============
Task 1: Citation Intent Classification (3-class: background, method, result)

Features:
  - SciBERT (allenai/scibert_scivocab_uncased) for scientific text
  - Weighted CrossEntropyLoss for class imbalance
  - Early stopping with patience
  - Saves best model based on macro F1
  - Progress bar in terminal
  - Evaluation each epoch with accuracy, F1 macro, F1 weighted
"""

import json
import torch
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score
from dataset_loader import prepare_dataset

# ──────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────
MODEL_NAME = "allenai/scibert_scivocab_uncased"   # domain-specific for scientific text
OUTPUT_DIR = "./results_intent"
SAVE_DIR = "./best_model_intent"
MAX_LENGTH = 256
BATCH_SIZE = 32         
EPOCHS = 20              # max epochs (early stopping will likely stop earlier)
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1       # 10% of total steps for warmup
PATIENCE = 3             # early stopping patience (epochs without improvement)
SEED = 42

# ──────────────────────────────────────────────
#  Load Data
# ──────────────────────────────────────────────
print("\n📦 Loading dataset...")
train_ds, test_ds, dev_ds, label2id, id2label, class_weights = prepare_dataset(
    "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label"
)

# Save label mapping
with open("label2id_intent.json", "w") as f:
    json.dump(label2id, f, indent=2)
print(f"✅ Label mapping saved to label2id_intent.json")

# ──────────────────────────────────────────────
#  Tokenizer
# ──────────────────────────────────────────────
print(f"\n🔤 Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

print("📝 Tokenizing datasets...")
train_ds = train_ds.map(tokenize, batched=True, desc="Tokenizing train")
dev_ds   = dev_ds.map(tokenize, batched=True, desc="Tokenizing dev")
test_ds  = test_ds.map(tokenize, batched=True, desc="Tokenizing test")

# Set format for PyTorch
train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
dev_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

# ──────────────────────────────────────────────
#  Model with Weighted Loss
# ──────────────────────────────────────────────
print(f"\n🧠 Loading model: {MODEL_NAME}")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id,
)

# Move class weights to the correct device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Device: {device}")

weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)


class WeightedTrainer(Trainer):
    """Custom Trainer that uses weighted CrossEntropyLoss for class imbalance."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fn = torch.nn.CrossEntropyLoss(weight=weights_tensor)
        loss = loss_fn(logits, labels)

        return (loss, outputs) if return_outputs else loss


# ──────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


# ──────────────────────────────────────────────
#  Training Arguments
# ──────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,     # larger batch for eval (no gradients)
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    warmup_ratio=WARMUP_RATIO,

    # Evaluation & saving
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    save_total_limit=2,                            # keep only 2 best checkpoints

    # Logging & progress
    logging_dir="./logs_intent",
    logging_steps=50,
    report_to="none",                              # disable wandb/mlflow
    disable_tqdm=False,                            # show progress bar ✅

    # Regularization / overfitting control
    label_smoothing_factor=0.1,                    # slight label smoothing to reduce overfitting
    fp16=torch.cuda.is_available(),                # mixed precision if GPU available

    seed=SEED,
)


# ──────────────────────────────────────────────
#  Trainer with Early Stopping
# ──────────────────────────────────────────────
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=dev_ds,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=PATIENCE)
    ],
)


# ──────────────────────────────────────────────
#  Train
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  🚀 STARTING TRAINING — Task 1: Citation Intent")
print("=" * 60)
print(f"  Model:          {MODEL_NAME}")
print(f"  Max epochs:     {EPOCHS}")
print(f"  Early stopping: patience={PATIENCE}")
print(f"  Batch size:     {BATCH_SIZE}")
print(f"  Learning rate:  {LEARNING_RATE}")
print(f"  Label smoothing: 0.1")
print(f"  Class weights:  {dict(zip(label2id.keys(), class_weights.tolist()))}")
print("=" * 60 + "\n")

trainer.train()


# ──────────────────────────────────────────────
#  Evaluate on Test Set
# ──────────────────────────────────────────────
print("\n" + "=" * 60)
print("  📊 EVALUATING ON TEST SET")
print("=" * 60)
results = trainer.evaluate(test_ds)
for key, val in results.items():
    print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")


# ──────────────────────────────────────────────
#  Save Best Model
# ──────────────────────────────────────────────
print(f"\n💾 Saving best model to {SAVE_DIR}...")
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
print(f"✅ Model saved to {SAVE_DIR}")
print("\n🎉 Training complete!")