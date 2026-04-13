"""
train_ml.py
===========
Fast classical machine learning baseline for Citation Context Analysis.
Trains 3-class intent models (background, method, result).
Uses TF-IDF features and evaluates multiple algorithms to find the best performing model.

Usage:
  python train_ml.py
"""

import time
import json
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from dataset_loader import prepare_dataset

def main():
    print(f"\n{'='*60}")
    print(f"  🚀 FAST ML TRAINING — Citation Intent")
    print(f"{'='*60}")

    # Load dataset
    print("📦 Loading datasets...")
    train_ds, test_ds, dev_ds, label2id, id2label, class_weights = prepare_dataset(
        "train.jsonl", "test.jsonl", "dev.jsonl", label_field="label"
    )
    
    with open("label2id_intent_ml.json", "w") as f:
        json.dump(label2id, f, indent=2)

    X_train = [item["text"] for item in train_ds]
    y_train = [item["label"] for item in train_ds]
    X_test = [item["text"] for item in test_ds]
    y_test = [item["label"] for item in test_ds]
    X_dev = [item["text"] for item in dev_ds]
    y_dev = [item["label"] for item in dev_ds]

    target_names = [id2label[i] for i in range(len(label2id))]

    # TF-IDF Vectorization
    max_feats = 10000
    min_df = 2
    print(f"\n🔤 Extracting TF-IDF features (max_features={max_feats}, min_df={min_df})...")
    vectorizer = TfidfVectorizer(max_features=max_feats, ngram_range=(1, 2), min_df=min_df, max_df=0.9)
    
    t0 = time.time()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    X_dev_vec = vectorizer.transform(X_dev)
    print(f"✅ Vectorization complete in {time.time() - t0:.2f}s")

    # Define candidate models with GridSearch Hyperparameter Tuning
    weight_dict = {i: float(w) for i, w in enumerate(class_weights)}
    grids = {
        "Logistic Regression": GridSearchCV(
            LogisticRegression(class_weight=weight_dict, max_iter=1000, random_state=42),
            param_grid={"C": [0.1, 1.0, 10.0]},
            cv=3, scoring="f1_macro", n_jobs=-1
        ),
        "Linear SVM": GridSearchCV(
            LinearSVC(class_weight=weight_dict, max_iter=2000, random_state=42, dual="auto"),
            param_grid={"C": [0.01, 0.1, 1.0]},
            cv=3, scoring="f1_macro", n_jobs=-1
        )
    }

    best_model_name = None
    best_f1_macro = 0.0
    best_model = None

    print(f"\n⚙️ Tuning & Training Candidate Models with 3-Fold CV...")
    for name, grid in grids.items():
        print(f"\n--- Training {name} ---")
        t0 = time.time()
        grid.fit(X_train_vec, y_train)
        model = grid.best_estimator_

        preds_dev = model.predict(X_dev_vec)
        f1_mac = f1_score(y_dev, preds_dev, average="macro")
        acc = accuracy_score(y_dev, preds_dev)
        
        print(f"  Best Params: {grid.best_params_}")
        print(f"  Time: {time.time() - t0:.2f}s")
        print(f"  Perf: Dev Accuracy {acc:.4f} | Dev F1 Macro {f1_mac:.4f}")

        if f1_mac > best_f1_macro:
            best_f1_macro = f1_mac
            best_model_name = name
            best_model = model

    print(f"\n🏆 Best Model Selected: {best_model_name} (Dev F1 Macro: {best_f1_macro:.4f})")

    print(f"\n📊 EVALUATING {best_model_name} ON TEST SET")
    print("-" * 60)
    preds_test = best_model.predict(X_test_vec)
    print(classification_report(y_test, preds_test, target_names=target_names, digits=4))

    save_path_model = "ml_model_intent_model.joblib"
    save_path_vec = "ml_model_intent_vectorizer.joblib"
    
    joblib.dump(vectorizer, save_path_vec)
    joblib.dump(best_model, save_path_model)
    print(f"\n🎉 ML Training complete! Intent models saved.")

if __name__ == "__main__":
    main()
