"""
PDF specifies F0.5 (precision-weighted) because:
"labeling a fake seed as real is a disaster"
F0.5 = (1 + 0.5²) × (precision × recall) / (0.5² × precision + recall)
"""
from sklearn.metrics import fbeta_score, precision_recall_curve, confusion_matrix
import matplotlib.pyplot as plt, seaborn as sns, numpy as np
import torch

def compute_f05(y_true, y_pred):
    """PDF-specified metric — precision weighted"""
    return fbeta_score(y_true, y_pred, beta=0.5, average='weighted')

def full_evaluation(model, test_loader, device, save_dir="results/"):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    # 1. F0.5 Score (PDF requirement)
    f05 = compute_f05(y_true, y_pred)
    print(f"F0.5 Score: {f05:.4f}")

    # 2. Precision-Recall Curve (PDF requirement)
    plt.figure(figsize=(10,6))
    precision, recall, _ = precision_recall_curve(y_true, y_pred, pos_label=1)
    plt.plot(recall, precision, color='#2ECC71', lw=2)
    plt.title("Precision-Recall Curve — SeedDetect")
    plt.savefig(f"{save_dir}/precision_recall_curve.png", dpi=150)

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
        xticklabels=['Genuine','Counterfeit','Moderate'],
        yticklabels=['Genuine','Counterfeit','Moderate'])
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)

    # 4. Inference speed benchmark (PDF: must be < 2s on CPU)
    import time
    times = []
    # Assumes test_images is available in scope or test_loader provides batch
    images, _ = next(iter(test_loader))
    for i in range(100):
        t0 = time.time()
        model(images[0:1].to('cpu'))
        times.append(time.time() - t0)
    avg_ms = np.mean(times) * 1000
    print(f"Avg inference: {avg_ms:.1f}ms ({'✅ PASS' if avg_ms < 2000 else '❌ FAIL'} < 2s)")
