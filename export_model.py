import torch
from train import build_model

model = build_model()
model.load_state_dict(torch.load("models/seeddetect.pt", map_location="cpu"))
model.eval()

dummy = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model, dummy,
    "models/seeddetect.onnx",
    opset_version=11,
    input_names=["image"],
    output_names=["logits"],
    dynamic_axes={"image":{0:"batch"},"logits":{0:"batch"}}
)

# Verify speed
import onnxruntime as ort, time, numpy as np
sess = ort.InferenceSession("models/seeddetect.onnx",
    providers=["CPUExecutionProvider"])
times = []
for _ in range(10):
    t0 = time.time()
    sess.run(None, {"image": dummy.numpy()})
    times.append(time.time() - t0)

avg_ms = np.mean(times) * 1000
print(f"ONNX avg inference: {avg_ms:.0f}ms")
print(f"{'PASS' if avg_ms < 2000 else 'FAIL'} — PDF requires < 2000ms")
print("Model exported: models/seeddetect.onnx")
