"""
dataset_loader.py
=================
Loads and preprocesses the ACL-ARC / SciCite citation context dataset.

Features:
  - Extracts 'string' as input text with optional section/key-citation prefix
  - Cleans whitespace and encoding artifacts
  - Builds label2id mapping from training labels
  - Computes class weights for imbalanced data
  - Supports both Task 1 (intent) and Task 2 (sentiment) loading
"""

import json
import re
import numpy as np
from datasets import Dataset
from sklearn.utils.class_weight import compute_class_weight


# ──────────────────────────────────────────────
#  Text Cleaning
# ──────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Clean citation text: fix whitespace, encoding artifacts."""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)           # collapse multiple whitespace
    text = text.replace('\u0026', '&')          # fix HTML ampersand encoding
    text = re.sub(r'\s([.,;:!?)])', r'\1', text)  # fix spaces before punctuation
    return text


def build_input_text(record: dict) -> str:
    """
    Build the model input text from a JSONL record.
    Adds section name prefix and key-citation flag for richer context.

    Example output:
        "[KeyCitation] [Section: Introduction] However, how frataxin interacts..."
    """
    text = clean_text(record.get("string", ""))

    # Add section name prefix
    section = record.get("sectionName", "")
    if section and isinstance(section, str) and section.strip():
        section = section.strip()
        text = f"[Section: {section}] {text}"

    # Add key-citation flag
    if record.get("isKeyCitation", False):
        text = f"[KeyCitation] {text}"

    return text


# ──────────────────────────────────────────────
#  JSONL Loader
# ──────────────────────────────────────────────

def load_jsonl(file_path: str, label_field: str = "label"):
    """
    Load a JSONL file and return list of dicts with 'text' and 'label'.

    Args:
        file_path:   Path to the .jsonl file
        label_field: Which field to use as label ('label' for intent, 'label2' for sentiment)

    Returns:
        List of {'text': str, 'label': str}
    """
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            label_val = obj.get(label_field)

            # Skip records without the requested label
            if label_val is None:
                continue
            # For sentiment, skip 'cant_determine' (too few samples)
            if label_field == "label2" and label_val == "cant_determine":
                continue

            data.append({
                "text": build_input_text(obj),
                "label": str(label_val)
            })
    return data


# ──────────────────────────────────────────────
#  Dataset Preparation
# ──────────────────────────────────────────────

def prepare_dataset(train_path: str, test_path: str, dev_path: str,
                    label_field: str = "label"):
    """
    Load, preprocess, and encode the citation context dataset.

    Args:
        train_path, test_path, dev_path: Paths to JSONL files
        label_field: 'label' for intent (3-class), 'label2' for sentiment (2-class)

    Returns:
        train_ds, test_ds, dev_ds:  HuggingFace Dataset objects
        label2id:                   dict mapping label string → int
        id2label:                   dict mapping int → label string
        class_weights:              numpy array of class weights (indexed by label id)
    """
    # Load raw data
    train_data = load_jsonl(train_path, label_field)
    test_data = load_jsonl(test_path, label_field)
    dev_data = load_jsonl(dev_path, label_field)

    print(f"[DataLoader] Loaded — Train: {len(train_data)}, Test: {len(test_data)}, Dev: {len(dev_data)}")

    # Create label mapping from training set
    labels = sorted(list(set(d["label"] for d in train_data)))
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    print(f"[DataLoader] Labels: {label2id}")

    # Encode labels as integers
    def encode(data):
        encoded = []
        for d in data:
            if d["label"] in label2id:
                encoded.append({
                    "text": d["text"],
                    "label": label2id[d["label"]]
                })
        return encoded

    train_encoded = encode(train_data)
    test_encoded = encode(test_data)
    dev_encoded = encode(dev_data)

    # Compute class weights for imbalanced data
    train_labels = np.array([d["label"] for d in train_encoded])
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(label2id)),
        y=train_labels
    )
    class_weights = class_weights.astype(np.float32)

    print(f"[DataLoader] Class weights: {dict(zip(labels, class_weights))}")

    # Print class distribution
    from collections import Counter
    dist = Counter(train_labels)
    total = len(train_labels)
    print(f"[DataLoader] Train distribution:")
    for idx in sorted(dist.keys()):
        count = dist[idx]
        print(f"  {id2label[idx]}: {count} ({count/total*100:.1f}%)")

    return (
        Dataset.from_list(train_encoded),
        Dataset.from_list(test_encoded),
        Dataset.from_list(dev_encoded),
        label2id,
        id2label,
        class_weights
    )


# ──────────────────────────────────────────────
#  Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Task 1: Citation Intent (3-class)")
    print("=" * 60)
    train_ds, test_ds, dev_ds, l2id, id2l, cw = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label"
    )
    print(f"\nSample: {train_ds[0]}")
    print()

    print("=" * 60)
    print("  Task 2: Citation Sentiment (2-class)")
    print("=" * 60)
    train_ds2, test_ds2, dev_ds2, l2id2, id2l2, cw2 = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label2"
    )
    print(f"\nSample: {train_ds2[0]}")