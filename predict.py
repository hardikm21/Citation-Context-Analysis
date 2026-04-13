"""
predict.py
==========
Run inference on custom citation sentences using trained models.

Usage:
  python predict.py                            # interactive mode
  python predict.py --text "Some citation..."  # single prediction
  python predict.py --task sentiment           # predict sentiment
"""

import argparse
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def load_model(task: str = "intent"):
    """Load the trained model and tokenizer for the specified task."""
    if task == "intent":
        model_dir = "./best_model_intent"
        label_file = "label2id_intent.json"
    else:
        model_dir = "./best_model_sentiment"
        label_file = "label2id_sentiment.json"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    with open(label_file, "r") as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return model, tokenizer, id2label, device


def predict(text: str, model, tokenizer, id2label, device):
    """Predict the label for a single citation text."""
    inputs = tokenizer(
        text, return_tensors="pt",
        truncation=True, padding=True, max_length=256
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred_id = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_id].item()

    return {
        "label": id2label[pred_id],
        "confidence": round(confidence, 4),
        "all_probs": {id2label[i]: round(probs[0][i].item(), 4) for i in range(len(id2label))}
    }


def main():
    parser = argparse.ArgumentParser(description="Citation Context Prediction")
    parser.add_argument("--text", type=str, default=None, help="Citation text to classify")
    parser.add_argument(
        "--task", type=str, default="intent",
        choices=["intent", "sentiment"],
        help="Which task: 'intent' or 'sentiment'"
    )
    args = parser.parse_args()

    print(f"\n🔮 Loading {args.task} model...")
    model, tokenizer, id2label, device = load_model(args.task)
    print(f"✅ Model loaded. Device: {device}")
    print(f"   Labels: {list(id2label.values())}\n")

    if args.text:
        # Single prediction
        result = predict(args.text, model, tokenizer, id2label, device)
        print(f"📌 Prediction: {result['label']} (conf: {result['confidence']})")
        print(f"   All probs: {result['all_probs']}")
    else:
        # Interactive mode
        print("=" * 50)
        print("  Interactive Mode — type 'quit' to exit")
        print("=" * 50)
        while True:
            text = input("\n📝 Enter citation text: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                print("👋 Bye!")
                break
            if not text:
                continue

            result = predict(text, model, tokenizer, id2label, device)
            print(f"   📌 Prediction: {result['label']} (confidence: {result['confidence']})")
            print(f"   📊 Probabilities: {result['all_probs']}")


if __name__ == "__main__":
    main()