import os, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

data = []
SEEDS = ["rice","wheat","maize","groundnut","coriander",
         "chickpea","green_gram","black_gram","sunflower","tomato"]

for seed in SEEDS:
    for label, class_id in [("genuine",0),("damaged",1),("counterfeit",2)]:
        folder = Path(f"seed_dataset/{seed}/{label}")
        if not folder.exists(): continue
        for img in folder.glob("*.jpg"):
            data.append({
                "filepath": str(img),
                "seed_type": seed,
                "label": label,
                "class_id": class_id
            })

df = pd.DataFrame(data)
print(f"Total images: {len(df)}")
print(df["label"].value_counts())

# Split
train, temp = train_test_split(df, test_size=0.3, stratify=df["class_id"], random_state=42)
val, test   = train_test_split(temp, test_size=0.5, stratify=temp["class_id"], random_state=42)

os.makedirs("data", exist_ok=True)
train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv",   index=False)
test.to_csv("data/test.csv",  index=False)

print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
print("CSVs saved to data/")
