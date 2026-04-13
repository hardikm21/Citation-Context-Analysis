"""
predict_ml.py
=============
Run interactive inference on custom citation sentences using the trained ML model.
Now features EXPLAINABLE AI (XAI) to highlight EXACTLY which words drove the prediction!
Automatically outputs a visual graphic (`xai_explanation.png`) for each sentence.

Usage:
  python predict_ml.py
"""

import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def explain_prediction(model, vectorizer, X_vec, pred_id, id2label, top_k=7):
    """
    Extracts purely mathematical glass-box explanations from a Linear model
    and graphs them visually using matplotlib!
    """
    if hasattr(model, 'coef_'):
        feature_names = vectorizer.get_feature_names_out()
        class_coefs = model.coef_[pred_id]
        
        # Multiply global coefficients by local sentence TF-IDF frequencies
        sentence_tfidf_values = X_vec.toarray()[0]
        contributions = class_coefs * sentence_tfidf_values
        
        # Extract features that actually appeared in the sentence
        non_zero_indices = sentence_tfidf_values.nonzero()[0]
        
        # Sort by ABSOLUTE contribution (so we capture heavy negative penalties too!)
        sorted_indices = sorted(non_zero_indices, key=lambda i: abs(contributions[i]), reverse=True)
        top_indices = sorted_indices[:top_k]
        
        if not top_indices:
            return "General sentence context (No dominant XAI keywords)"
        
        words = [feature_names[i] for i in top_indices]
        scores = [contributions[i] for i in top_indices]

        # Reverse so the most impactful word sits at the very top of the horizontal chart
        words.reverse()
        scores.reverse()

        # Green for positive impact (pushed toward the class), Red for negative impact (pushed away)
        colors = ['#2ca02c' if s > 0 else '#d62728' for s in scores]

        # ------------- DRAW THE GRAPH ----------------
        plt.figure(figsize=(8, 5))
        plt.barh(words, scores, color=colors, edgecolor='black', linewidth=1.2)
        
        # Add labels dynamically
        plt.xlabel("Mathematical Weight Contribution", fontsize=11)
        plt.title(f"XAI Glass-Box: Why the model predicted [{id2label[pred_id]}]", fontsize=13, fontweight='bold')
        
        # Draw a vertical line exactly at 0
        plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
        plt.grid(axis='x', linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig("xai_explanation.png", dpi=150, bbox_inches='tight')
        plt.close()
        # ---------------------------------------------

        # Build terminal string
        explanation = []
        for w, s in zip(reversed(words), reversed(scores)):
            if s > 0:
                explanation.append(f"\"{w}\" (+{s:.2f})")
            else:
                explanation.append(f"\"{w}\" ({s:.2f})")
                
        terminal_msg = ", ".join(explanation)
        terminal_msg += "\n   🖼️  VISUAL GRAPH SAVED TO -> 'xai_explanation.png'"
        return terminal_msg
    
    return "XAI not accessible for this model topography."

def main():
    print(f"\n🔮 Loading ML Intent model with XAI Graphics...")
    try:
        vectorizer = joblib.load("ml_model_intent_vectorizer.joblib")
        model = joblib.load("ml_model_intent_model.joblib")
        with open("label2id_intent_ml.json", "r") as f:
            id2label = {int(v): k for k, v in json.load(f).items()}
        print(f"✅ Glass-Box Model loaded! Labels: {list(id2label.values())}\n")
    except FileNotFoundError:
        print("❌ Error: Models not found. Run 'python train_ml.py' first!")
        return

    print("=" * 60)
    print("  Interactive ML & Visual XAI Mode — type 'quit' to exit")
    print("=" * 60)
    
    while True:
        text = input("\n📝 Enter citation text: ").strip()
        if text.lower() in ("quit", "exit", "q"):
            print("👋 Bye!")
            break
        if not text:
            continue

        # Extract features and predict
        X_vec = vectorizer.transform([text])
        pred_id = model.predict(X_vec)[0]
        prediction_label = id2label[pred_id]
        
        # Base Prediction Printout
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_vec)[0]
            print(f"\n   📌 Prediction: [{prediction_label}] (Confidence: {probs[pred_id]:.2%})")
        else:
            decision_dist = model.decision_function(X_vec)[0]
            print(f"\n   📌 Prediction: [{prediction_label}] (Hyperplane distance: {decision_dist[pred_id]:.4f})")

        # EXPLAINABLE AI (XAI) Printout & Graph
        explanation_string = explain_prediction(model, vectorizer, X_vec, pred_id, id2label)
        print(f"   🧠 XAI 'Glass-Box' Drivers: {explanation_string}")

if __name__ == "__main__":
    main()
