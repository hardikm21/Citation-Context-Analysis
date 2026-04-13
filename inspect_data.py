import json
from collections import Counter

results = []

for split_name, filepath in [("TRAIN", "train.jsonl"), ("TEST", "test.jsonl"), ("DEV", "dev.jsonl")]:
    lines = open(filepath, encoding="utf-8").readlines()
    
    count_with_label2 = 0
    label2_vals = Counter()
    
    for line in lines:
        obj = json.loads(line.strip())
        if "label2" in obj and obj["label2"] is not None:
            count_with_label2 += 1
            label2_vals[obj["label2"]] += 1
    
    results.append(f"\n{'='*50}")
    results.append(f"  {split_name}: {filepath}")
    results.append(f"{'='*50}")
    results.append(f"Total records: {len(lines)}")
    results.append(f"Records WITH label2 (non-null): {count_with_label2}")
    results.append(f"Records WITHOUT label2: {len(lines) - count_with_label2}")
    if count_with_label2 > 0:
        results.append(f"\nlabel2 distribution:")
        for val, cnt in label2_vals.most_common():
            results.append(f"  {val}: {cnt} ({cnt/count_with_label2*100:.1f}%)")
    
    # Show samples
    results.append(f"\n--- Samples with label2 ---")
    shown = 0
    for i, line in enumerate(lines):
        obj = json.loads(line.strip())
        if "label2" in obj and obj["label2"] is not None:
            results.append(f"Line {i}: label={obj['label']}, label2={obj['label2']}")
            results.append(f"  text: {obj['string'][:120]}...")
            shown += 1
            if shown >= 3:
                break

with open("label2_analysis.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(results))

print("Done! Written to label2_analysis.txt")
