# download_seeds.py
# Run: pip install requests pillow
# Gets 5 images per seed per class from Unsplash free API

import requests, os, time
from pathlib import Path

# Free Unsplash access key — get at unsplash.com/developers (free)
UNSPLASH_KEY = "RX4RcTZATB9uUtl8b_QmiM-K57GBnIRsXPOMj5tjWw4"

SEEDS = {
    "rice":       ["rice grain seed","rice seed damaged disease"],
    "wheat":      ["wheat grain seed","wheat seed damaged shriveled"],
    "maize":      ["corn maize seed kernel","corn seed damaged fungal"],
    "groundnut":  ["peanut groundnut seed","groundnut seed damaged"],
    "coriander":  ["coriander seed spice","coriander seed broken"],
    "chickpea":   ["chickpea chana seed","chickpea seed cracked"],
    "green_gram": ["green gram mung bean","mung bean seed damaged"],
    "black_gram": ["black gram urad seed","black gram seed discolored"],
    "sunflower":  ["sunflower seed","sunflower seed hollow damaged"],
    "tomato":     ["tomato seed","tomato seed damaged discolored"],
}

def download_images(query, folder, count=5):
    Path(folder).mkdir(parents=True, exist_ok=True)
    url = "https://api.unsplash.com/search/photos"
    params = {"query": query, "per_page": count, "client_id": UNSPLASH_KEY}
    res = requests.get(url, params=params).json()
    
    for i, photo in enumerate(res.get("results", [])[:count]):
        img_url = photo["urls"]["small"]
        img_data = requests.get(img_url).content
        filepath = f"{folder}/img_{i+1:02d}.jpg"
        with open(filepath, "wb") as f:
            f.write(img_data)
        print(f"  [OK] Downloaded: {filepath}")
        time.sleep(0.5)

# Download all seeds
for seed, queries in SEEDS.items():
    print(f"\n[INFO] Downloading {seed}...")
    download_images(queries[0], f"seed_dataset/{seed}/genuine")
    download_images(queries[1], f"seed_dataset/{seed}/damaged")

print("\n[DONE] All done! Zip the seed_dataset folder.")
