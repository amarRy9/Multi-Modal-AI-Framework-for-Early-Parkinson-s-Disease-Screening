"""Train a grouped-CV transfer-learning CNN and create held-out Grad-CAMs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
DEFAULT_DATA = REPO / "Datasets" / "handwriting"
DEFAULT_OUTPUT = BACKEND / "runs" / "m4"
MODEL_NAME = "resnet18"
IMAGE_SIZE = 224


def collect_records(data_root, kind):
    root = Path(data_root) / kind
    records = []
    for split in ("training", "testing"):
        for label, class_name in ((0, "healthy"), (1, "parkinson")):
            for path in sorted((root / split / class_name).glob("*.png")):
                match = re.match(r"(V\d+)", path.stem)
                if not match:
                    raise ValueError(f"Cannot determine participant group from filename: {path.name}")
                records.append({"path": path, "label": label, "group": match.group(1)})
    if not records or {row["label"] for row in records} != {0, 1}:
        raise ValueError(f"Expected PNGs in {root}/{{training,testing}}/{{healthy,parkinson}}.")
    return records


def make_transforms():
    from torchvision import transforms

    train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomAffine(degrees=7, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    valid = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return train, valid


class DrawingDataset:
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch
        from PIL import Image

        row = self.records[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, torch.tensor(row["label"], dtype=torch.long)


def create_model(pretrained=True):
    import timm

    model = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=2)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad = True
    return model


def fit(model, loader, optimizer, criterion, device, epochs):
    import torch

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        examples = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            examples += len(labels)
        print(f"epoch {epoch + 1}/{epochs} loss={total_loss / max(examples, 1):.4f}")


def predict(model, loader, device):
    import torch

    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for images, target in loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.extend(target.numpy())
    return np.asarray(probabilities), np.asarray(labels)


def calculate_metrics(labels, probabilities):
    predictions = probabilities >= 0.5
    return {
        "auc": round(float(roc_auc_score(labels, probabilities)), 4),
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predictions)), 4),
        "sensitivity": round(float(recall_score(labels, predictions, zero_division=0)), 4),
        "specificity": round(float(recall_score(labels, predictions, pos_label=0, zero_division=0)), 4),
    }


def validate_splits(splits, labels):
    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        if len(np.unique(labels[train_idx])) != 2 or len(np.unique(labels[valid_idx])) != 2:
            raise ValueError(f"Fold {fold} does not contain both classes; reduce --folds or add subject groups.")


def save_gradcam(model, image_path, transform, output_path, device):
    import cv2
    import torch
    from PIL import Image

    activations = {}
    gradients = {}

    def capture_activation(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda gradient: gradients.__setitem__("value", gradient))

    layer = model.layer4
    handle = layer.register_forward_hook(capture_activation)
    with Image.open(image_path) as source:
        original = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(tensor)
    target_class = int(logits.argmax(dim=1).item())
    logits[0, target_class].backward()
    handle.remove()

    activation = activations["value"].detach()
    gradient = gradients["value"].detach()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = torch.relu((weights * activation).sum(dim=1))[0].cpu().numpy()
    heatmap = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
    heatmap = heatmap / max(float(heatmap.max()), 1e-8)
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    base = np.asarray(original, dtype=np.uint8)
    overlay = cv2.addWeighted(base, 0.55, colored, 0.45, 0)
    Image.fromarray(overlay).save(output_path)


def run_kind(kind, records, args, device):
    import torch
    from torch.utils.data import DataLoader, Subset

    labels = np.asarray([row["label"] for row in records], dtype=np.int64)
    groups = np.asarray([row["group"] for row in records])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    validate_splits(splits, labels)
    train_transform, valid_transform = make_transforms()
    dataset = DrawingDataset(records, valid_transform)
    oof = np.full(len(records), np.nan, dtype=float)
    folds = []
    output_root = Path(args.output_dir) / kind
    cam_root = output_root / "gradcam_oof"
    output_root.mkdir(parents=True, exist_ok=True)
    cam_root.mkdir(parents=True, exist_ok=True)
    cam_count = 0

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        model = create_model(pretrained=True).to(device)
        train_dataset = DrawingDataset(records, train_transform)
        train_loader = DataLoader(
            Subset(train_dataset, train_idx.tolist()),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
        )
        valid_loader = DataLoader(
            Subset(dataset, valid_idx.tolist()),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        counts = np.bincount(labels[train_idx], minlength=2)
        class_weights = torch.tensor(
            len(train_idx) / (2 * np.maximum(counts, 1)),
            dtype=torch.float32,
            device=device,
        )
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=args.learning_rate,
            weight_decay=1e-4,
        )
        fit(model, train_loader, optimizer, criterion, device, args.epochs)
        fold_probabilities, fold_labels = predict(model, valid_loader, device)
        oof[valid_idx] = fold_probabilities
        folds.append({
            "fold": fold,
            "n_train": int(len(train_idx)),
            "n_test": int(len(valid_idx)),
            "held_out_groups": sorted(set(groups[valid_idx])),
            **calculate_metrics(fold_labels, fold_probabilities),
        })

        remaining = max(args.gradcam_samples - cam_count, 0)
        for index in valid_idx[:remaining]:
            path = records[index]["path"]
            out_path = cam_root / f"fold{fold}_{records[index]['label']}_{path.stem}.png"
            save_gradcam(model, path, valid_transform, out_path, device)
            cam_count += 1
        del model, optimizer, train_loader, valid_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if np.isnan(oof).any():
        raise RuntimeError(f"{kind}: missing out-of-fold predictions.")
    metrics = {
        "model": MODEL_NAME,
        "task": kind,
        "n_samples": len(records),
        "n_groups": int(len(set(groups))),
        "cv": f"{args.folds}-fold StratifiedGroupKFold by filename participant prefix",
        "note": "The dataset's predefined train/test split is not used because participant prefixes overlap between splits.",
        "folds": folds,
        "out_of_fold": calculate_metrics(labels, oof),
        "gradcam_oof_images": cam_count,
    }
    with (output_root / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    final_model = create_model(pretrained=True).to(device)
    full_train = DrawingDataset(records, train_transform)
    full_loader = DataLoader(full_train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    counts = np.bincount(labels, minlength=2)
    class_weights = torch.tensor(
        len(labels) / (2 * np.maximum(counts, 1)),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in final_model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    fit(final_model, full_loader, optimizer, torch.nn.CrossEntropyLoss(weight=class_weights), device, args.epochs)
    torch.save({
        "architecture": MODEL_NAME,
        "image_size": IMAGE_SIZE,
        "class_to_idx": {"healthy": 0, "parkinson": 1},
        "state_dict": final_model.cpu().state_dict(),
        "metrics": metrics,
    }, output_root / "model.pt")
    print(f"{kind} out-of-fold metrics: {json.dumps(metrics['out_of_fold'])}")
    print(f"Saved model and held-out Grad-CAMs under {output_root}")


def main():
    parser = argparse.ArgumentParser(description="Train transfer-learning handwriting CNNs with grouped CV.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Root containing spiral/ and wave/.")
    parser.add_argument("--kind", choices=("spiral", "wave", "both"), default="spiral")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradcam-samples", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="Check image files and grouped folds without loading weights.")
    args = parser.parse_args()
    if args.folds < 2 or args.epochs < 1 or args.batch_size < 1 or args.gradcam_samples < 0:
        parser.error("folds must be >= 2, epochs and batch-size positive, and gradcam-samples non-negative.")

    kinds = ("spiral", "wave") if args.kind == "both" else (args.kind,)
    datasets = {kind: collect_records(args.data, kind) for kind in kinds}
    for kind, records in datasets.items():
        labels = np.asarray([row["label"] for row in records])
        groups = np.asarray([row["group"] for row in records])
        splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
        splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
        validate_splits(splits, labels)
        print(f"{kind}: {len(records)} images, {len(set(groups))} filename participant groups.")
        for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
            print(f"  fold {fold}: train={len(train_idx)}, held-out={len(valid_idx)}")
    if args.dry_run:
        return

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}. Pretrained ResNet18 weights may download on first run.")
    for kind, records in datasets.items():
        run_kind(kind, records, args, device)


if __name__ == "__main__":
    main()
