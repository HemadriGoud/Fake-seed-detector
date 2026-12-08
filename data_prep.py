"""
Generates genuine + counterfeit seed image dataset.
Genuine: download from public datasets (Rice Image Dataset on Kaggle)
Counterfeit: programmatically degrade genuine images
"""
import cv2, numpy as np, os, shutil
from pathlib import Path

def generate_counterfeit(img: np.ndarray) -> np.ndarray:
    """
    Simulate fake seeds by degrading genuine images.
    Matches PDF: "Programmatically degrade genuine images by adjusting
    brightness, adding noise, or shifting colors"
    """
    result = img.copy().astype(np.float32)

    # 1. Industrial dye simulation — aggressive hue/saturation shift
    hsv = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:,:,0] = (hsv[:,:,0] + np.random.uniform(30, 90)) % 180
    hsv[:,:,1] = np.clip(hsv[:,:,1] * np.random.uniform(1.5, 2.5), 0, 255)
    result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    # 2. Gaussian noise — simulate poor quality
    sigma = np.random.uniform(15, 40)
    noise = np.random.normal(0, sigma, result.shape)
    result = np.clip(result + noise, 0, 255)

    # 3. Brightness reduction — old/stored seeds
    result = result * np.random.uniform(0.4, 0.7)

    # 4. Slight blur — surface degradation
    ksize = np.random.choice([3, 5])
    result = cv2.GaussianBlur(result.astype(np.uint8), (ksize, ksize), 0).astype(np.float32)

    # 5. Random color cast — chemical dye
    cast = np.array([np.random.uniform(0, 40), np.random.uniform(0, 20), np.random.uniform(0, 40)])
    result = np.clip(result + cast, 0, 255)

    # 6. Pixel corruption — 5-15% damaged surface
    corrupt_mask = np.random.random(result.shape[:2]) < np.random.uniform(0.05, 0.15)
    result[corrupt_mask] = np.random.randint(0, 255, size=(corrupt_mask.sum(), 3))

    return result.astype(np.uint8)

def prepare_dataset(genuine_dir: str, output_dir: str):
    Path(f"{output_dir}/genuine").mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/counterfeit").mkdir(parents=True, exist_ok=True)

    for img_path in Path(genuine_dir).glob("**/*.jpg"):
        img = cv2.imread(str(img_path))
        if img is None: continue
        # Save genuine
        dst_g = f"{output_dir}/genuine/{img_path.stem}.jpg"
        cv2.imwrite(dst_g, img)
        # Generate and save counterfeit
        fake = generate_counterfeit(img)
        dst_f = f"{output_dir}/counterfeit/{img_path.stem}_fake.jpg"
        cv2.imwrite(dst_f, fake)
    print("Dataset prepared.")
