"""Compare AST and wav2vec2 on the local Parkinson's voice clips.

The local filenames do not include speaker IDs. Cross-validation therefore
holds out consecutive blocks of clips, not verified subjects.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from app.features import load_audio

DEFAULT_DATA = REPO / "Datasets" / "voice dataset" / "Voice_Dataset"
DEFAULT_OUTPUT = BACKEND / "runs" / "m3"
SAMPLE_RATE = 16000
CHECKPOINTS = {
    "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "wav2vec2": "facebook/wav2vec2-base",
}


def collect_records(data_root, block_size):
    records = []
    for label, folder in ((0, "Healthy"), (1, "Parkinsons")):
        files = sorted((Path(data_root) / folder).glob("*.wav"))
        for index, path in enumerate(files):
            records.append({
                "path": path,
                "label": label,
                "group": f"{label}:{index // block_size}",
            })
    if not records or not {row["label"] for row in records} == {0, 1}:
        raise ValueError(f"Expected WAV files in Healthy/ and Parkinsons/ under {data_root}")
    return records


def load_records(records):
    audio = []
    kept = []
    for row in records:
        try:
            samples = load_audio(row["path"].read_bytes(), sr=SAMPLE_RATE)
            if len(samples) < SAMPLE_RATE // 2:
                raise ValueError("recording is shorter than 0.5 seconds")
            audio.append(samples)
            kept.append(row)
        except Exception as exc:
            print(f"Skipping {row['path']}: {exc}", file=sys.stderr)
    if not kept or {row["label"] for row in kept} != {0, 1}:
        raise ValueError("Could not load usable WAV clips from both classes.")
    return audio, kept


class AudioDataset:
    def __init__(self, audio, labels):
        self.audio = audio
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.audio[index], int(self.labels[index])


def make_collator(feature_extractor):
    import torch

    def collate(rows):
        waveforms, labels = zip(*rows)
        batch = feature_extractor(
            list(waveforms),
            sampling_rate=SAMPLE_RATE,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

    return collate


def build_model(name, checkpoint, num_labels=2):
    from transformers import (
        ASTFeatureExtractor,
        ASTForAudioClassification,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForSequenceClassification,
    )

    label2id = {"healthy": 0, "parkinson": 1}
    id2label = {value: key for key, value in label2id.items()}
    if name == "ast":
        extractor = ASTFeatureExtractor.from_pretrained(checkpoint)
        model = ASTForAudioClassification.from_pretrained(
            checkpoint,
            num_labels=num_labels,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True,
        )
    else:
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(
            checkpoint,
            num_labels=num_labels,
            label2id=label2id,
            id2label=id2label,
            ignore_mismatched_sizes=True,
        )
        model.freeze_feature_encoder()
    return extractor, model


def train_epoch(model, loader, optimizer, device, torch):
    model.train()
    total_loss = 0.0
    examples = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        count = batch["labels"].shape[0]
        total_loss += float(output.loss.detach()) * count
        examples += count
    return total_loss / max(examples, 1)


def predict(model, loader, device, torch):
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**{key: value for key, value in batch.items() if key != "labels"}).logits
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())
    return np.asarray(probabilities), np.asarray(labels)


def calculate_metrics(y_true, probabilities):
    prediction = probabilities >= 0.5
    return {
        "auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "auprc": round(float(average_precision_score(y_true, probabilities)), 4),
        "accuracy": round(float(accuracy_score(y_true, prediction)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, prediction)), 4),
        "sensitivity": round(float(recall_score(y_true, prediction, zero_division=0)), 4),
        "specificity": round(float(recall_score(y_true, prediction, pos_label=0, zero_division=0)), 4),
    }


def validate_splits(splits, labels):
    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        if len(np.unique(labels[train_idx])) != 2 or len(np.unique(labels[valid_idx])) != 2:
            raise ValueError(f"Fold {fold} does not contain both classes; reduce --folds or use more groups.")


def run_model(name, audio, records, args, device):
    import torch
    from torch.utils.data import DataLoader, Subset

    checkpoint = CHECKPOINTS[name]
    labels = np.asarray([row["label"] for row in records], dtype=np.int64)
    groups = np.asarray([row["group"] for row in records])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    validate_splits(splits, labels)
    oof = np.full(len(labels), np.nan, dtype=float)
    fold_rows = []
    dataset = AudioDataset(audio, labels)
    output_root = Path(args.output_dir) / name
    output_root.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        extractor, model = build_model(name, checkpoint)
        model.to(device)
        collate = make_collator(extractor)
        train_loader = DataLoader(
            Subset(dataset, train_idx.tolist()),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collate,
        )
        valid_loader = DataLoader(
            Subset(dataset, valid_idx.tolist()),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=args.learning_rate,
        )
        for epoch in range(args.epochs):
            loss = train_epoch(model, train_loader, optimizer, device, torch)
            print(f"{name} fold {fold}/{args.folds} epoch {epoch + 1}/{args.epochs} loss={loss:.4f}")
        fold_probabilities, fold_labels = predict(model, valid_loader, device, torch)
        oof[valid_idx] = fold_probabilities
        fold_rows.append({
            "fold": fold,
            "n_train": int(len(train_idx)),
            "n_test": int(len(valid_idx)),
            **calculate_metrics(fold_labels, fold_probabilities),
        })
        del model, extractor, optimizer, train_loader, valid_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if np.isnan(oof).any():
        raise RuntimeError("Cross-validation did not produce an out-of-fold score for every clip.")

    metrics = {
        "model": name,
        "checkpoint": checkpoint,
        "n_samples": len(records),
        "n_groups": int(len(set(groups))),
        "cv": f"{args.folds}-fold StratifiedGroupKFold",
        "grouping_note": (
            f"Blocks of {args.block_size} consecutive clips per class; filenames have no speaker IDs. "
            "These are not subject-wise results."
        ),
        "subject_level_aggregation": "Not available without speaker IDs.",
        "folds": fold_rows,
        **calculate_metrics(labels, oof),
    }
    with (output_root / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    extractor, model = build_model(name, checkpoint)
    model.to(device)
    collate = make_collator(extractor)
    full_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    for epoch in range(args.epochs):
        loss = train_epoch(model, full_loader, optimizer, device, torch)
        print(f"{name} final fit epoch {epoch + 1}/{args.epochs} loss={loss:.4f}")
    model.save_pretrained(output_root / "model")
    extractor.save_pretrained(output_root / "model")
    print(f"{name} out-of-fold metrics: {json.dumps(calculate_metrics(labels, oof))}")
    print(f"Saved final model and processor to {output_root / 'model'}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune AST and/or wav2vec2 on the local voice dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Folder containing Healthy/ and Parkinsons/.")
    parser.add_argument("--model", choices=("ast", "wav2vec2", "both"), default="ast")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--dry-run", action="store_true", help="Check files and grouped folds without downloading models.")
    args = parser.parse_args()
    if args.folds < 2 or args.block_size < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("folds must be >= 2; block-size, epochs, and batch-size must be positive.")

    rows = collect_records(args.data, args.block_size)
    labels = np.asarray([row["label"] for row in rows])
    groups = np.asarray([row["group"] for row in rows])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    validate_splits(splits, labels)
    print(f"Found {len(rows)} WAV clips, {len(set(groups))} proxy groups.")
    print("WARNING: groups are filename-order blocks, not known subjects.")
    for index, (train_idx, test_idx) in enumerate(splits, start=1):
        print(f"fold {index}: train={len(train_idx)}, held-out={len(test_idx)}")
    if args.dry_run:
        return

    audio, rows = load_records(rows)
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
    names = ("ast", "wav2vec2") if args.model == "both" else (args.model,)
    for name in names:
        run_model(name, audio, rows, args, device)


if __name__ == "__main__":
    main()
