import cv2, numpy as np, os
from pathlib import Path

def generate_counterfeit(img):
    result = img.copy().astype(np.float32)

    # 1. Industrial dye simulation
    hsv = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,0] = (hsv[:,:,0] + np.random.uniform(30, 90)) % 180
    hsv[:,:,1] = np.clip(hsv[:,:,1] * np.random.uniform(1.5, 2.5), 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # 2. Gaussian noise
    noise = np.random.normal(0, np.random.uniform(15, 40), result.shape)
    result = np.clip(result + noise, 0, 255)

    # 3. Brightness reduction
    result = result * np.random.uniform(0.4, 0.7)

    # 4. Blur
    ksize = np.random.choice([3, 5])
    result = cv2.GaussianBlur(result.astype(np.uint8), (ksize, ksize), 0).astype(np.float32)

    # 5. Color cast
    cast = np.array([np.random.uniform(0,40), np.random.uniform(0,20), np.random.uniform(0,40)])
    result = np.clip(result + cast, 0, 255)

    # 6. Pixel corruption
    mask = np.random.random(result.shape[:2]) < np.random.uniform(0.05, 0.15)
    result[mask] = np.random.randint(0, 255, size=(mask.sum(), 3))

    return result.astype(np.uint8)

SEEDS = ["rice","wheat","maize","groundnut","coriander",
         "chickpea","green_gram","black_gram","sunflower","tomato"]

for seed in SEEDS:
    genuine_dir = Path(f"seed_dataset/{seed}/genuine")
    counterfeit_dir = Path(f"seed_dataset/{seed}/counterfeit")
    counterfeit_dir.mkdir(parents=True, exist_ok=True)

    for img_path in genuine_dir.glob("*.jpg"):
        img = cv2.imread(str(img_path))
        if img is None: continue
        fake = generate_counterfeit(img)
        out = counterfeit_dir / f"{img_path.stem}_fake.jpg"
        cv2.imwrite(str(out), fake)
        print(f"Generated: {out}")

print("\nAll counterfeit images generated!")
