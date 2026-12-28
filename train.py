
import argparse
import json
import os
import random
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import MLPBaseline, SimpleCNN, count_parameters


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_loaders(args):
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

    assert {p.split("/")[2] for p in test_paths} == set(classes)

    archive = hf_hub_download(
        repo_id="mohanty/PlantVillage",
        filename="data.zip",
        repo_type="dataset",
    )

    zf = zipfile.ZipFile(archive)
    archive_files = set(zf.namelist())

    assert all(p in archive_files for p in train_paths + test_paths)

    train_samples = sorted([
        (p, class_to_idx[p.split("/")[2]])
        for p in train_paths
    ])

    test_samples = sorted([
        (p, class_to_idx[p.split("/")[2]])
        for p in test_paths
    ])

    labels = np.array([y for _, y in train_samples])
    indices = np.arange(len(train_samples))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.1,
        stratify=labels,
        random_state=0,
    )

    if not 0 < args.data_fraction <= 1:
        raise ValueError("--data-fraction must be greater than 0 and at most 1")

    if args.data_fraction < 1:
        train_idx, _ = train_test_split(
            train_idx,
            train_size=args.data_fraction,
            stratify=labels[train_idx],
            random_state=0,
        )

    augmentation = (
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
        ]
        if args.augment else []
    )

    train_tf = transforms.Compose(
        augmentation + [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    eval_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    class PlantVillage(Dataset):
        def __init__(self, samples, selected_indices, tf):
            self.samples = samples
            self.indices = selected_indices
            self.tf = tf

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            path, label = self.samples[int(self.indices[i])]
            with zf.open(path) as f:
                img = Image.open(f).convert("RGB")
                img.load()
            return self.tf(img), label

    class TestDataset(Dataset):
        def __init__(self, samples, tf):
            self.samples = samples
            self.tf = tf

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            path, label = self.samples[i]
            with zf.open(path) as f:
                img = Image.open(f).convert("RGB")
                img.load()
            return self.tf(img), label

    common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": False,
    }

    train_loader = DataLoader(
        PlantVillage(train_samples, train_idx, train_tf),
        shuffle=True,
        **common,
    )

    val_loader = DataLoader(
        PlantVillage(train_samples, val_idx, eval_tf),
        shuffle=False,
        **common,
    )

    test_loader = None

    if args.eval_test:
        test_loader = DataLoader(
            TestDataset(test_samples, eval_tf),
            shuffle=False,
            **common,
        )

    print(f"Classes: {len(classes)}")
    print(f"Official training images: {len(train_samples)}")
    print(f"Validation images: {len(val_idx)}")
    print(f"Training subset: {len(train_idx)}")
    print(f"Official test images: {len(test_samples)}")

    return train_loader, val_loader, test_loader, classes


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, predictions = [], []

    for x, y in loader:
        x = x.to(device)
        predictions.append(model(x).argmax(1).cpu())
        ys.append(y)

    y = torch.cat(ys).numpy()
    p = torch.cat(predictions).numpy()

    return {
        "accuracy": float((p == y).mean()),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "per_class": classification_report(
            y, p, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=["mlp", "cnn"], required=True)
    parser.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-test", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_loader, val_loader, test_loader, classes = get_loaders(args)

    if args.model == "mlp":
        model = MLPBaseline(num_classes=len(classes))
    else:
        model = SimpleCNN(
            num_classes=len(classes),
            channels=tuple(args.channels),
        )

    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_acc = -1
    best_state = None
    patience_left = args.patience

    os.makedirs("results/checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            seen += len(y)

        scheduler.step()

        val = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d} | "
            f"loss {total_loss / seen:.4f} | "
            f"val_acc {val['accuracy']:.4f} | "
            f"val_macroF1 {val['macro_f1']:.4f}"
        )

        if val["accuracy"] > best_acc:
            best_acc = val["accuracy"]
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_state)
    val_results = evaluate(model, val_loader, device)

    tag = (
        f"{args.model}_frac{args.data_fraction}_"
        f"aug{int(args.augment)}_seed{args.seed}_"
        f"ch{'-'.join(map(str, args.channels)) if args.model == 'cnn' else 'na'}"
    )

    checkpoint_path = f"results/checkpoints/{tag}.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "model": args.model,
        "channels": args.channels,
        "classes": classes,
        "parameters": count_parameters(model),
    }, checkpoint_path)

    run = {
        "model": args.model,
        "channels": args.channels if args.model == "cnn" else None,
        "parameters": count_parameters(model),
        "data_fraction": args.data_fraction,
        "augment": args.augment,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "best_validation": val_results,
        "checkpoint": checkpoint_path,
    }

    if args.eval_test:
        print("Evaluating official test set...")
        run["official_test"] = evaluate(model, test_loader, device)

    os.makedirs("results", exist_ok=True)

    with open(f"results/{tag}.json", "w") as f:
        json.dump(run, f, indent=2)

    with open("results/results.jsonl", "a") as f:
        f.write(json.dumps(run) + "\n")

    print("\nSaved:", f"results/{tag}.json")
    print("Validation accuracy:", round(val_results["accuracy"], 4))
    print("Validation macro F1:", round(val_results["macro_f1"], 4))

    if args.eval_test:
        print("Official test accuracy:", round(run["official_test"]["accuracy"], 4))
        print("Official test macro F1:", round(run["official_test"]["macro_f1"], 4))


if __name__ == "__main__":
    main()
