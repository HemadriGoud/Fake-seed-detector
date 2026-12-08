"""Generate a dummy ONNX model for frontend dev without real training."""
import torch
import torch.nn as nn
import os
import numpy as np

class DummySeedModel(nn.Module):
    """Tiny model that accepts (1,3,224,224) and outputs 3 logits."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(16, 3)
        # Needed by gradcam_utils.py  (model_pt.layer4[-1])
        self.layer4 = nn.Sequential(nn.Conv2d(3, 3, 1))

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    model = DummySeedModel()
    model.eval()

    # Save full model as .pt (for Grad-CAM)
    torch.save(model, "models/seeddetect.pt")
    print("✅ Saved models/seeddetect.pt")

    # Export to ONNX using torch.onnx
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, "models/seeddetect.onnx",
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    print("✅ Saved models/seeddetect.onnx")

    # Quick sanity check with ONNX Runtime
    import onnxruntime as ort
    sess = ort.InferenceSession("models/seeddetect.onnx", providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": dummy.numpy()})
    print(f"✅ ONNX inference OK — logits shape: {np.array(out[0]).shape}")
