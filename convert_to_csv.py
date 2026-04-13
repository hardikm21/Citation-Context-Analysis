import json
import pandas as pd

data = []

with open("train.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        data.append({
            "citation_context": obj["string"],
            "label": obj["label"]
        })

df = pd.DataFrame(data)

df.to_csv("citation_data.csv", index=False)

print("CSV file created successfully!")