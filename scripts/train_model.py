"""Train and validate an EfficientNet-B0 HAM10000 baseline; never evaluate test."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import yaml
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CLASS_TO_INDEX, INDEX_TO_CLASS  # noqa: E402
from src.data.loaders import create_dataloaders  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HAM10000 EfficientNet-B0 training")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--output-dir", default="reports/training/efficientnet_b0")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def read_config(path: str) -> dict:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    with resolved.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config["architecture"] != "efficientnet_b0" or config["num_classes"] != 7:
        raise ValueError("This baseline requires EfficientNet-B0 with seven classes")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_model(pretrained: bool) -> nn.Module:
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    input_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(input_features, len(CLASS_TO_INDEX))
    return model


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    frozen_backbone: bool,
    max_batches: int | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    if training and frozen_backbone:
        model.features.eval()  # Do not update pretrained BatchNorm statistics.

    loss_sum = 0.0
    count = 0
    correct = 0
    actual: list[int] = []
    predicted: list[int] = []
    start = time.perf_counter()
    for batch_number, batch in enumerate(loader, start=1):
        if max_batches is not None and batch_number > max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch_predictions = logits.argmax(dim=1)
        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        count += batch_size
        correct += (batch_predictions == labels).sum().item()
        actual.extend(labels.cpu().tolist())
        predicted.extend(batch_predictions.cpu().tolist())
        if training and batch_number % 50 == 0:
            print(f"  train batches: {batch_number}/{len(loader)}", flush=True)
    if count == 0:
        raise RuntimeError("No batches were processed")
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "macro_f1": f1_score(actual, predicted, labels=list(INDEX_TO_CLASS), average="macro", zero_division=0),
        "samples": count,
        "seconds": time.perf_counter() - start,
        "actual": actual,
        "predicted": predicted,
    }


def save_history(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(rows: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in rows], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in rows], label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [row["train_accuracy"] for row in rows], label="train")
    axes[1].plot(epochs, [row["validation_accuracy"] for row in rows], label="validation")
    axes[1].set_title("Accuracy")
    axes[2].plot(epochs, [row["validation_macro_f1"] for row in rows], label="validation")
    axes[2].set_title("Macro F1")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


def save_validation_details(actual: list[int], predicted: list[int], output_dir: Path) -> None:
    labels = list(INDEX_TO_CLASS)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0
    )
    with (output_dir / "best_validation_by_class.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for index, code in INDEX_TO_CLASS.items():
            writer.writerow([code, precision[index], recall[index], f1[index], support[index]])
    matrix = confusion_matrix(actual, predicted, labels=labels)
    with (output_dir / "best_validation_confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *CLASS_TO_INDEX])
        for code, row in zip(CLASS_TO_INDEX, matrix):
            writer.writerow([code, *row])
    fig, axis = plt.subplots(figsize=(7, 6))
    display = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(labels, CLASS_TO_INDEX, rotation=45, ha="right")
    axis.set_yticks(labels, CLASS_TO_INDEX)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=8)
    fig.colorbar(display, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "best_validation_confusion_matrix.png", dpi=250)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    set_seed(int(config["seed"]))
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets, loaders, data_config = create_dataloaders(PROJECT_ROOT, args.data_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = bool(config["pretrained"]) and not args.no_pretrained
    model = make_model(pretrained).to(device)
    class_weights = datasets["train"].class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    metadata = {
        "architecture": config["architecture"],
        "pretrained_imagenet": pretrained,
        "device": str(device),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "seed": config["seed"],
        "class_order": list(CLASS_TO_INDEX),
        "train_images": len(datasets["train"]),
        "validation_images": len(datasets["validation"]),
        "test_images_reserved": len(datasets["test"]),
        "batch_size": data_config.batch_size,
        "class_weights": class_weights.cpu().tolist(),
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "config": config,
    }
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"device={device}; pretrained={pretrained}; train={len(datasets['train'])}; validation={len(datasets['validation'])}", flush=True)

    if args.smoke_test:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=float(config["head_learning_rate"]))
        train = run_epoch(model, loaders["train"], criterion, device, optimizer, True, max_batches=2)
        validation = run_epoch(model, loaders["validation"], criterion, device, None, True, max_batches=2)
        report = {
            "train_loss": train["loss"],
            "validation_loss": validation["loss"],
            "train_samples": train["samples"],
            "validation_samples": validation["samples"],
            "train_seconds": train["seconds"],
            "validation_seconds": validation["seconds"],
            "note": "Pipeline check only; not a scientific model result",
        }
        (output_dir / "smoke_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return

    rows: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    no_improvement = 0
    started = time.perf_counter()
    stages = [("head", int(config["head_epochs"])), ("fine_tune", int(config["fine_tune_epochs"]))]
    for stage, stage_epochs in stages:
        frozen = stage == "head"
        for parameter in model.features.parameters():
            parameter.requires_grad = not frozen
        if frozen:
            optimizer = torch.optim.AdamW(
                model.classifier.parameters(), lr=float(config["head_learning_rate"]),
                weight_decay=float(config["weight_decay"]),
            )
        else:
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": float(config["backbone_learning_rate"])},
                    {"params": model.classifier.parameters(), "lr": float(config["fine_tune_head_learning_rate"])},
                ],
                weight_decay=float(config["weight_decay"]),
            )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        if not frozen:
            no_improvement = 0
        for _ in range(stage_epochs):
            epoch = len(rows) + 1
            print(f"epoch {epoch}/{sum(count for _, count in stages)}; stage={stage}", flush=True)
            train = run_epoch(model, loaders["train"], criterion, device, optimizer, frozen)
            validation = run_epoch(model, loaders["validation"], criterion, device, None, frozen)
            scheduler.step(validation["macro_f1"])
            row = {
                "epoch": epoch,
                "stage": stage,
                "train_loss": train["loss"],
                "validation_loss": validation["loss"],
                "train_accuracy": train["accuracy"],
                "validation_accuracy": validation["accuracy"],
                "train_macro_f1": train["macro_f1"],
                "validation_macro_f1": validation["macro_f1"],
                "train_seconds": train["seconds"],
                "validation_seconds": validation["seconds"],
                "backbone_lr": 0 if frozen else optimizer.param_groups[0]["lr"],
                "classifier_lr": optimizer.param_groups[-1]["lr"],
            }
            rows.append(row)
            save_history(rows, output_dir / "epoch_history.csv")
            plot_history(rows, output_dir / "learning_curves.png")
            if validation["macro_f1"] > best_f1:
                best_f1 = validation["macro_f1"]
                best_epoch = epoch
                no_improvement = 0
                torch.save(
                    {"model_state_dict": model.state_dict(), "epoch": epoch, "validation_macro_f1": best_f1, "class_order": list(CLASS_TO_INDEX), "config": config},
                    output_dir / "best_model.pt",
                )
                save_validation_details(validation["actual"], validation["predicted"], output_dir)
            else:
                no_improvement += 1
            print(f"  loss train={train['loss']:.4f} val={validation['loss']:.4f}; val macro-F1={validation['macro_f1']:.4f}; best epoch={best_epoch}; seconds={train['seconds'] + validation['seconds']:.0f}", flush=True)
            if not frozen and no_improvement >= int(config["early_stopping_patience"]):
                print("Early stopping", flush=True)
                break
        if not frozen and no_improvement >= int(config["early_stopping_patience"]):
            break
    summary = {"best_epoch": best_epoch, "best_validation_macro_f1": best_f1, "epochs_completed": len(rows), "total_seconds": time.perf_counter() - started, "test_evaluated": False}
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
