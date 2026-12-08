import os
import shutil
import random
from pathlib import Path

# Mapping matching class_map.json
CLASS_MAPPING = {
    "rice": "0_rice",
    "wheat": "1_wheat",
    "maize": "2_maize",
    "groundnut": "3_groundnut",
    "coriander": "4_coriander",
    "chickpea": "5_chickpea",
    "green_gram": "6_green_gram",
    "black_gram": "7_black_gram",
    "sunflower": "8_sunflower",
    "tomato": "9_tomato"
}

source_dir = Path("seed_dataset")
train_dir = Path("dataset/train")
val_dir = Path("dataset/val")

train_dir.mkdir(parents=True, exist_ok=True)
val_dir.mkdir(parents=True, exist_ok=True)

count_moved = 0
for seed_name, folder_name in CLASS_MAPPING.items():
    seed_source = source_dir / seed_name
    
    target_train = train_dir / folder_name
    target_val = val_dir / folder_name
    target_train.mkdir(exist_ok=True)
    target_val.mkdir(exist_ok=True)
    
    if not seed_source.exists():
        continue
        
    # Gather all images from genuine and damaged subfolders
    all_images = []
    for sub in ["genuine", "damaged"]:
        sub_path = seed_source / sub
        if sub_path.exists():
            for img in sub_path.glob("*.jpg"):
                all_images.append(img)
                
    # Randomly shuffle and split 80% train, 20% val
    random.shuffle(all_images)
    split_idx = int(len(all_images) * 0.8)
    
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    for i, img_path in enumerate(train_images):
        new_name = f"{seed_name}_{i:03d}.jpg"
        shutil.copy(img_path, target_train / new_name)
        count_moved += 1
        
    for i, img_path in enumerate(val_images):
        new_name = f"{seed_name}_val_{i:03d}.jpg"
        shutil.copy(img_path, target_val / new_name)
        count_moved += 1

print(f"Successfully organized {count_moved} images into PyTorch ImageFolder layout in dataset/train and dataset/val!")
