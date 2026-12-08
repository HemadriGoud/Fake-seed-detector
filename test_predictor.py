import numpy as np
from models.predictor import SeedPredictor

try:
    predictor = SeedPredictor()
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res = predictor.predict(dummy_img)
    print("Success:")
    print(res)
except Exception as e:
    import traceback
    traceback.print_exc()
