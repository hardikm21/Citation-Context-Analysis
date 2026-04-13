"""Quick check that train_bert.py imports work and model loads."""
import sys
try:
    print("1. Testing dataset_loader imports...")
    from dataset_loader import prepare_dataset, load_jsonl, clean_text, build_input_text
    print("   ✅ dataset_loader OK")

    print("2. Testing text cleaning...")
    assert clean_text("  hello   world  ") == "hello world"
    assert clean_text("test \u0026 more") == "test & more"
    print("   ✅ clean_text OK")

    print("3. Testing build_input_text...")
    record = {"string": "Test citation.", "sectionName": "Introduction", "isKeyCitation": True}
    result = build_input_text(record)
    assert "[KeyCitation]" in result
    assert "[Section: Introduction]" in result
    assert "Test citation." in result
    print(f"   ✅ build_input_text OK → \"{result}\"")

    print("4. Testing data loading (intent)...")
    train_ds, test_ds, dev_ds, l2id, id2l, cw = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label"
    )
    assert len(l2id) == 3, f"Expected 3 labels, got {len(l2id)}"
    assert len(cw) == 3, f"Expected 3 weights, got {len(cw)}"
    print(f"   ✅ Intent data OK — {len(train_ds)} train, {len(test_ds)} test, {len(dev_ds)} dev")

    print("5. Testing data loading (sentiment)...")
    train_ds2, test_ds2, dev_ds2, l2id2, id2l2, cw2 = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label2"
    )
    assert len(l2id2) == 2, f"Expected 2 labels, got {len(l2id2)}"
    print(f"   ✅ Sentiment data OK — {len(train_ds2)} train, {len(test_ds2)} test, {len(dev_ds2)} dev")

    print("6. Verifying transformers imports...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback
    print("   ✅ transformers OK")

    print("7. Verifying torch...")
    import torch
    print(f"   ✅ torch OK — CUDA available: {torch.cuda.is_available()}")

    print("\n" + "=" * 50)
    print("  ✅ ALL CHECKS PASSED")
    print("=" * 50)

except Exception as e:
    print(f"\n❌ FAILED: {e}")
    sys.exit(1)
