from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b0
from torchvision.transforms import InterpolationMode


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "model_2_finetuned"
DATA_DIR = ROOT / "data" / "raw" / "ham10000"
OUTPUT = ROOT / "reports" / "threshold_calibration"
OUTPUT.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_ORDER)}
TARGET_RECALL = 0.85

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


class ValidationDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            tensor = EVAL_TRANSFORM(image.convert("RGB"))
        return tensor, CLASS_TO_INDEX[row.dx], row.image_id


def binary_metrics(actual: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    predicted = score >= threshold
    tp = int(np.sum(predicted & actual))
    fn = int(np.sum(~predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    tn = int(np.sum(~predicted & ~actual))
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "support": tp + fn,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "sensitivity": recall,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }


def threshold_for_minimum_recall(actual: np.ndarray, score: np.ndarray, minimum: float) -> float:
    positive_scores = np.sort(score[actual])[::-1]
    required_true_positives = math.ceil(minimum * len(positive_scores))
    return float(positive_scores[required_true_positives - 1])


def main():
    manifest = pd.read_csv(MODEL_DIR / "ham_validation.csv")
    image_paths = {
        path.stem: str(path)
        for path in DATA_DIR.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    manifest["image_path"] = manifest.image_id.map(image_paths)
    if manifest.image_path.isna().any():
        raise FileNotFoundError(f"Не найдено изображений: {manifest.image_path.isna().sum()}")

    checkpoint = torch.load(MODEL_DIR / "model_2_finetuned.pt", map_location="cpu", weights_only=False)
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_ORDER))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    loader = DataLoader(ValidationDataset(manifest), batch_size=32, shuffle=False, num_workers=0)
    all_probabilities, all_actual, all_ids = [], [], []
    with torch.inference_mode():
        for batch_index, (images, labels, image_ids) in enumerate(loader, start=1):
            probabilities = model(images).softmax(1).numpy()
            all_probabilities.append(probabilities)
            all_actual.extend(labels.numpy().tolist())
            all_ids.extend(image_ids)
            print(f"Validation: {batch_index}/{len(loader)}", flush=True)

    probabilities = np.concatenate(all_probabilities)
    actual_indices = np.asarray(all_actual)
    probability_table = pd.DataFrame({"image_id": all_ids, "actual_class": [CLASS_ORDER[i] for i in actual_indices]})
    for index, name in enumerate(CLASS_ORDER):
        probability_table[f"score_{name}"] = probabilities[:, index]
    probability_table.to_csv(OUTPUT / "validation_probabilities.csv", index=False)

    validation_rows = []
    for index, name in enumerate(CLASS_ORDER):
        actual = actual_indices == index
        threshold = threshold_for_minimum_recall(actual, probabilities[:, index], TARGET_RECALL)
        validation_rows.append({"class": name, **binary_metrics(actual, probabilities[:, index], threshold)})
    validation_thresholds = pd.DataFrame(validation_rows)
    validation_thresholds.to_csv(OUTPUT / "class_thresholds_validation.csv", index=False)

    # Независимая проверка уже зафиксированных порогов на сохранённых внешних прогнозах.
    external = pd.read_csv(MODEL_DIR / "improved_external_predictions.csv")
    external_rows = []
    threshold_lookup = validation_thresholds.set_index("class").threshold.to_dict()
    for name in CLASS_ORDER:
        actual = external.dx.eq(name).to_numpy()
        score = external[f"score_{name}"].to_numpy()
        external_rows.append({"class": name, **binary_metrics(actual, score, threshold_lookup[name])})
    external_results = pd.DataFrame(external_rows)
    external_results.to_csv(OUTPUT / "fixed_thresholds_external_test.csv", index=False)

    # Курсовой рисунок: что получилось на calibration и на независимом внешнем test.
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    x = np.arange(len(CLASS_ORDER))
    width = 0.36
    for axis, table, title in (
        (axes[0], validation_thresholds, "Validation: подбор порогов"),
        (axes[1], external_results, "External test: фиксированные пороги"),
    ):
        sensitivity = table.sensitivity.to_numpy() * 100
        specificity = table.specificity.to_numpy() * 100
        first = axis.bar(x - width / 2, sensitivity, width, label="Чувствительность", color="#E68635")
        second = axis.bar(x + width / 2, specificity, width, label="Специфичность", color="#3A9D78")
        axis.axhspan(85, 90, color="#2878B5", alpha=0.10, label="Цель 85–90%")
        axis.set_xticks(x, CLASS_ORDER)
        axis.set_ylim(0, 108)
        axis.set_ylabel("Значение, %")
        axis.set_title(title, fontweight="bold")
        axis.grid(axis="y", alpha=0.2)
        axis.bar_label(first, fmt="%.1f", padding=2, fontsize=8, rotation=90)
        axis.bar_label(second, fmt="%.1f", padding=2, fontsize=8, rotation=90)
        axis.legend(frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.suptitle("Классовые пороги EfficientNet-B0 при целевой чувствительности ≥85%", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT / "threshold_sensitivity_specificity.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT / "threshold_sensitivity_specificity.svg", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "selection_dataset": "HAM10000 validation",
        "minimum_target_sensitivity": TARGET_RECALL,
        "rule": "highest one-vs-rest threshold with validation sensitivity >= target",
        "external_test_used_for_selection": False,
        "checkpoint_epoch": int(checkpoint["epoch"]),
    }
    (OUTPUT / "threshold_calibration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nVALIDATION")
    print(validation_thresholds.to_string(index=False))
    print("\nEXTERNAL TEST")
    print(external_results.to_string(index=False))
    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()
