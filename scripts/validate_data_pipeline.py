"""Validate HAM10000 DataLoaders and visualize training augmentations."""

from __future__ import annotations

import random
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CLASS_NAMES_RU, CLASS_TO_INDEX  # noqa: E402
from src.data.loaders import create_dataloaders  # noqa: E402
from src.data.transforms import build_train_transform  # noqa: E402


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SPLIT_ORDER = ["train", "validation", "test"]


def denormalize(tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    mean_tensor = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    image = tensor.cpu() * std_tensor + mean_tensor
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def save_augmentation_preview(train_dataset, config) -> None:
    samples_per_class = 1
    variants = 3
    transform = build_train_transform(config.as_transform_mapping())
    fig, axes = plt.subplots(
        len(CLASS_TO_INDEX),
        variants + 1,
        figsize=(12, 2.7 * len(CLASS_TO_INDEX)),
        squeeze=False,
    )

    for row_index, class_code in enumerate(CLASS_TO_INDEX):
        sample_row = (
            train_dataset.metadata[train_dataset.metadata["dx"].eq(class_code)]
            .sample(n=samples_per_class, random_state=config.seed)
            .iloc[0]
        )
        image_path = PROJECT_ROOT / sample_row["image_path"]
        with Image.open(image_path) as source:
            original = source.convert("RGB").copy()

        axes[row_index, 0].imshow(original)
        axes[row_index, 0].set_title("Исходное")
        axes[row_index, 0].set_ylabel(
            f"{class_code}\n{CLASS_NAMES_RU[class_code]}",
            rotation=0,
            ha="right",
            va="center",
            labelpad=72,
            fontsize=10,
        )

        for variant_index in range(variants):
            variant_seed = config.seed + row_index * 100 + variant_index
            random.seed(variant_seed)
            np.random.seed(variant_seed)
            torch.manual_seed(variant_seed)
            transformed = transform(original)
            axes[row_index, variant_index + 1].imshow(
                denormalize(
                    transformed,
                    config.normalization["mean"],
                    config.normalization["std"],
                )
            )
            axes[row_index, variant_index + 1].set_title(
                f"Аугментация {variant_index + 1}"
            )

        for ax in axes[row_index]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Примеры аугментации обучающей выборки HAM10000",
        fontsize=17,
        y=0.995,
    )
    fig.tight_layout(rect=(0.14, 0, 1, 0.985))
    fig.savefig(FIGURES_DIR / "augmentation_preview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    datasets, loaders, config = create_dataloaders(PROJECT_ROOT)
    checks: list[tuple[str, object, bool]] = []
    summaries: list[dict[str, object]] = []

    expected_shape = (3, config.image_size, config.image_size)
    for split in SPLIT_ORDER:
        batch = next(iter(loaders[split]))
        images = batch["image"]
        labels = batch["label"]
        valid_shape = tuple(images.shape[1:]) == expected_shape
        valid_dtype = images.dtype == torch.float32
        finite = bool(torch.isfinite(images).all())
        label_range_valid = bool(
            labels.min() >= 0 and labels.max() < len(CLASS_TO_INDEX)
        )
        checks.extend(
            [
                (f"{split}_batch_shape", str(tuple(images.shape)), valid_shape),
                (f"{split}_float32", str(images.dtype), valid_dtype),
                (f"{split}_finite_values", finite, finite),
                (f"{split}_label_range", f"{int(labels.min())}..{int(labels.max())}", label_range_valid),
            ]
        )
        present_classes = set(datasets[split].metadata["dx"])
        all_classes_present = present_classes == set(CLASS_TO_INDEX)
        checks.append(
            (f"{split}_contains_all_classes", all_classes_present, all_classes_present)
        )
        summaries.append(
            {
                "split": split,
                "dataset_size": len(datasets[split]),
                "batch_size": images.shape[0],
                "channels": images.shape[1],
                "height": images.shape[2],
                "width": images.shape[3],
                "batch_min": float(images.min()),
                "batch_max": float(images.max()),
            }
        )

    lesion_sets = {
        split: set(datasets[split].metadata["lesion_id"]) for split in SPLIT_ORDER
    }
    for left, right in combinations(SPLIT_ORDER, 2):
        overlap = len(lesion_sets[left] & lesion_sets[right])
        checks.append((f"{left}_{right}_lesion_overlap", overlap, overlap == 0))

    evaluation_sample_a = datasets["validation"][0]["image"]
    evaluation_sample_b = datasets["validation"][0]["image"]
    evaluation_deterministic = bool(torch.equal(evaluation_sample_a, evaluation_sample_b))
    checks.append(
        ("validation_transform_is_deterministic", evaluation_deterministic, evaluation_deterministic)
    )

    train_variants = [datasets["train"][0]["image"] for _ in range(3)]
    train_is_stochastic = any(
        not torch.equal(train_variants[0], variant) for variant in train_variants[1:]
    )
    checks.append(("train_transform_is_stochastic", train_is_stochastic, train_is_stochastic))

    _, first_fresh_loaders, _ = create_dataloaders(PROJECT_ROOT)
    first_fresh_batch = next(iter(first_fresh_loaders["train"]))
    _, second_fresh_loaders, _ = create_dataloaders(PROJECT_ROOT)
    second_fresh_batch = next(iter(second_fresh_loaders["train"]))
    loader_reproducible = bool(
        first_fresh_batch["image_id"] == second_fresh_batch["image_id"]
        and torch.equal(first_fresh_batch["image"], second_fresh_batch["image"])
        and torch.equal(first_fresh_batch["label"], second_fresh_batch["label"])
    )
    checks.append(
        ("fresh_train_loader_is_reproducible", loader_reproducible, loader_reproducible)
    )

    validation_table = pd.DataFrame(checks, columns=["check", "value", "passed"])
    if not validation_table["passed"].all():
        failed = validation_table.loc[~validation_table["passed"], "check"].tolist()
        raise RuntimeError(f"Конвейер данных не прошёл проверки: {failed}")

    class_counts = datasets["train"].class_counts()
    class_weights = datasets["train"].class_weights()
    weights_table = pd.DataFrame(
        {
            "class_code": list(CLASS_TO_INDEX),
            "class_index": list(CLASS_TO_INDEX.values()),
            "image_count": [int(class_counts[code]) for code in CLASS_TO_INDEX],
            "class_weight": class_weights.tolist(),
        }
    )

    pd.DataFrame(summaries).to_csv(
        METRICS_DIR / "data_pipeline_summary.csv", index=False, encoding="utf-8-sig"
    )
    validation_table.to_csv(
        METRICS_DIR / "data_pipeline_validation.csv", index=False, encoding="utf-8-sig"
    )
    weights_table.to_csv(
        METRICS_DIR / "class_weights.csv", index=False, encoding="utf-8-sig"
    )
    save_augmentation_preview(datasets["train"], config)

    print("\n=== Проверка конвейера данных ===")
    print(pd.DataFrame(summaries).to_string(index=False))
    print("\nПроверки:")
    print(validation_table.to_string(index=False))
    print("\nВеса классов обучающей выборки:")
    print(weights_table.to_string(index=False))
    print(f"\nВизуализация: {FIGURES_DIR / 'augmentation_preview.png'}")


if __name__ == "__main__":
    main()
