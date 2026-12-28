
import json
import os
import zipfile

import torch
from PIL import Image
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import MLPBaseline, SimpleCNN, count_parameters

BATCH_SIZE = 32
DEVICE = "cpu"

print("Loading official PlantVillage test manifest...")
ds = load_dataset("mohanty/PlantVillage")

train_paths = [
    r["text"] for r in ds["train"]
    if r["text"].startswith("raw/color/")
]

test_paths = [
    r["text"] for r in ds["test"]
    if r["text"].startswith("raw/color/")
]

classes = sorted({p.split("/")[2] for p in train_paths})
class_to_idx = {name: i for i, name in enumerate(classes)}

samples = [
    (p, class_to_idx[p.split("/")[2]])
    for p in test_paths
]
samples.sort()

archive = hf_hub_download(
    repo_id="mohanty/PlantVillage",
    filename="data.zip",
    repo_type="dataset",
)

zf = zipfile.ZipFile(archive)
archive_files = set(zf.namelist())

assert all(p in archive_files for p, _ in samples)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

class TestDataset(Dataset):
    def __len__(self):
        return len(samples)

    def __getitem__(self, i):
        path, label = samples[i]
        with zf.open(path) as f:
            image = Image.open(f).convert("RGB")
            image.load()
        return transform(image), label

loader = DataLoader(
    TestDataset(),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

os.makedirs("results", exist_ok=True)

checkpoints = [
    "results/checkpoints/cnn_frac1.0_aug0_seed0_ch32-64-128.pt",
    "results/checkpoints/mlp_frac1.0_aug0_seed0_chna.pt",
]

for checkpoint_path in checkpoints:
    print("\nEvaluating:", os.path.basename(checkpoint_path))

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    assert checkpoint["classes"] == classes

    if checkpoint["model"] == "mlp":
        model = MLPBaseline(num_classes=len(classes))
    else:
        model = SimpleCNN(
            num_classes=len(classes),
            channels=tuple(checkpoint["channels"]),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in loader:
            predictions = model(x).argmax(1)
            y_true.extend(y.numpy().tolist())
            y_pred.extend(predictions.numpy().tolist())

    result = {
        "model": checkpoint["model"],
        "parameters": count_parameters(model),
        "test_images": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
        ).tolist(),
    }

    tag = checkpoint["model"]

    with open(f"results/final_test_{tag}.json", "w") as f:
        json.dump(result, f, indent=2)

    print("Test images:", result["test_images"])
    print("Test accuracy:", round(result["accuracy"], 4))
    print("Test macro F1:", round(result["macro_f1"], 4))
    print("Saved:", f"results/final_test_{tag}.json")

print("\nFINAL TEST EVALUATION COMPLETE.")
