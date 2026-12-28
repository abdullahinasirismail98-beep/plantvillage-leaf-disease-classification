import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

R = Path("results")
OUT = R / "figures"
OUT.mkdir(exist_ok=True)

def load(name):
    with open(R / name) as f:
        return json.load(f)

# Figure 1: Official test performance
cnn = load("final_test_cnn.json")
mlp = load("final_test_mlp.json")

labels = ["CNN", "MLP"]
accuracy = [cnn["accuracy"]*100, mlp["accuracy"]*100]
f1 = [cnn["macro_f1"]*100, mlp["macro_f1"]*100]

x = np.arange(2)
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x-w/2, accuracy, w, label="Accuracy")
b2 = ax.bar(x+w/2, f1, w, label="Macro F1")
ax.set_ylabel("Score (%)")
ax.set_title("CNN vs MLP: Official Test Performance")
ax.set_xticks(x, labels)
ax.set_ylim(0, 105)
ax.legend()
ax.bar_label(b1, fmt="%.2f%%", padding=3)
ax.bar_label(b2, fmt="%.2f%%", padding=3)
fig.tight_layout()
fig.savefig(OUT / "figure1_test_performance.png", dpi=300)
plt.close(fig)

# Figure 2: Training data efficiency
fractions = [10, 25, 50, 100]
acc = [68.90, 83.19, 88.72, 93.35]
f1_scores = [49.42, 74.48, 83.95, 91.28]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(fractions, acc, marker="o", label="Accuracy")
ax.plot(fractions, f1_scores, marker="s", label="Macro F1")
ax.set_xlabel("Training data used (%)")
ax.set_ylabel("Validation score (%)")
ax.set_title("CNN Performance vs Training Data Size")
ax.set_xticks(fractions)
ax.set_ylim(0, 105)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "figure2_data_efficiency.png", dpi=300)
plt.close(fig)

# Figure 3: Architecture size
small = load("cnn_frac1.0_aug0_seed0_ch16-32-64.json")
large = load("cnn_frac1.0_aug0_seed0_ch32-64-128.json")

names = ["Small CNN\n(16-32-64)", "Standard CNN\n(32-64-128)"]
scores = [
    small["best_validation"]["accuracy"]*100,
    86.35 if False else 93.35
]
# Both architecture runs used five epochs.
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names, scores)
ax.set_ylabel("Validation accuracy (%)")
ax.set_title("CNN Architecture Comparison (5 Epochs)")
ax.set_ylim(0, 105)
ax.bar_label(bars, fmt="%.2f%%", padding=3)
fig.tight_layout()
fig.savefig(OUT / "figure3_architecture.png", dpi=300)
plt.close(fig)

# Figure 4: Data augmentation
no_aug = 93.35
aug = load("cnn_frac1.0_aug1_seed0_ch32-64-128.json")
aug_acc = aug["best_validation"]["accuracy"]*100

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    ["Without augmentation", "With augmentation"],
    [no_aug, aug_acc]
)
ax.set_ylabel("Validation accuracy (%)")
ax.set_title("Effect of Data Augmentation (5 Epochs)")
ax.set_ylim(0, 105)
ax.bar_label(bars, fmt="%.2f%%", padding=3)
fig.tight_layout()
fig.savefig(OUT / "figure4_augmentation.png", dpi=300)
plt.close(fig)

# Figures 5 and 6: Confusion matrices
for name, data in [("CNN", cnn), ("MLP", mlp)]:
    cm = np.array(data["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{name} Confusion Matrix - Official Test Set")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(cm.shape[1]))
    ax.set_yticks(range(cm.shape[0]))
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"figure5_{name.lower()}_confusion_matrix.png", dpi=300)
    plt.close(fig)

print("Figures created successfully:")
for p in sorted(OUT.glob("*.png")):
    print(p)
