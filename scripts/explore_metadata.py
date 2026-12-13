"""Create reproducible exploratory visualizations for the HAM10000 dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ham10000"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 4
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES_RU = {
    "akiec": "Актинический кератоз",
    "bcc": "Базальноклеточная карцинома",
    "bkl": "Доброкачественные кератозы",
    "df": "Дерматофиброма",
    "mel": "Меланома",
    "nv": "Меланоцитарный невус",
    "vasc": "Сосудистые образования",
}
SEX_NAMES_RU = {
    "female": "Женский",
    "male": "Мужской",
    "unknown": "Не указан",
}
LOCALIZATION_NAMES_RU = {
    "abdomen": "Живот",
    "acral": "Акральная область",
    "back": "Спина",
    "chest": "Грудная клетка",
    "ear": "Ухо",
    "face": "Лицо",
    "foot": "Стопа",
    "genital": "Генитальная область",
    "hand": "Кисть",
    "lower extremity": "Нижняя конечность",
    "neck": "Шея",
    "scalp": "Волосистая часть головы",
    "trunk": "Туловище",
    "unknown": "Не указано",
    "upper extremity": "Верхняя конечность",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Визуальный и демографический анализ HAM10000."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Каталог распакованного датасета HAM10000.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=SAMPLES_PER_CLASS,
        help="Количество изображений каждого класса в демонстрационной сетке.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Случайное зерно для воспроизводимого отбора изображений.",
    )
    return parser.parse_args()


def find_metadata(dataset_dir: Path) -> Path:
    matches = list(dataset_dir.rglob("HAM10000_metadata.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            "Ожидался ровно один HAM10000_metadata.csv, "
            f"но найдено: {len(matches)}"
        )
    return matches[0]


def build_image_index(dataset_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in dataset_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in index:
                raise ValueError(f"Обнаружен повторяющийся файл изображения: {path.stem}")
            index[path.stem] = path
    return index


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "figure.dpi": 120,
        }
    )


def save_sample_grid(
    metadata: pd.DataFrame,
    image_index: dict[str, Path],
    samples_per_class: int,
    seed: int,
) -> None:
    fig, axes = plt.subplots(
        len(CLASS_ORDER),
        samples_per_class,
        figsize=(3.2 * samples_per_class, 2.65 * len(CLASS_ORDER)),
        squeeze=False,
    )

    for row_index, class_code in enumerate(CLASS_ORDER):
        class_rows = metadata[metadata["dx"].eq(class_code)]
        if len(class_rows) < samples_per_class:
            raise ValueError(
                f"Для класса {class_code} недостаточно изображений: {len(class_rows)}"
            )
        samples = class_rows.sample(n=samples_per_class, random_state=seed)

        for column_index, row in enumerate(samples.itertuples(index=False)):
            image_path = image_index.get(row.image_id)
            if image_path is None:
                raise FileNotFoundError(f"Не найдено изображение {row.image_id}")
            with Image.open(image_path) as source:
                image = source.convert("RGB").copy()

            ax = axes[row_index, column_index]
            ax.imshow(image)
            ax.set_title(row.image_id, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if column_index == 0:
                ax.set_ylabel(
                    f"{class_code}\n{CLASS_NAMES_RU[class_code]}",
                    fontsize=10,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=72,
                )

    fig.suptitle(
        "Примеры изображений семи диагностических классов HAM10000",
        fontsize=17,
        y=0.995,
    )
    fig.tight_layout(rect=(0.14, 0, 1, 0.985))
    fig.savefig(FIGURES_DIR / "sample_grid_by_class.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_age_analysis(metadata: pd.DataFrame) -> None:
    plot_data = metadata.copy()
    plot_data["class"] = plot_data["dx"].map(
        lambda code: f"{code} — {CLASS_NAMES_RU.get(code, code)}"
    )
    class_labels = [f"{code} — {CLASS_NAMES_RU[code]}" for code in CLASS_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    sns.histplot(
        data=plot_data,
        x="age",
        bins=18,
        color="#2C7FB8",
        edgecolor="white",
        ax=axes[0],
    )
    mean_age = plot_data["age"].mean()
    median_age = plot_data["age"].median()
    axes[0].axvline(mean_age, color="#D95F02", linestyle="--", label=f"Среднее: {mean_age:.1f}")
    axes[0].axvline(median_age, color="#1B9E77", linestyle=":", label=f"Медиана: {median_age:.1f}")
    axes[0].set_title("Общее распределение возраста")
    axes[0].set_xlabel("Возраст, лет")
    axes[0].set_ylabel("Количество изображений")
    axes[0].legend()

    sns.boxplot(
        data=plot_data,
        y="class",
        x="age",
        order=class_labels,
        color="#80B1D3",
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Возраст по диагностическим классам")
    axes[1].set_xlabel("Возраст, лет")
    axes[1].set_ylabel("Диагностический класс")

    fig.suptitle("Возрастные характеристики HAM10000", fontsize=17)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "age_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_sex_analysis(metadata: pd.DataFrame) -> None:
    plot_data = metadata.copy()
    plot_data["sex_ru"] = plot_data["sex"].fillna("unknown").map(SEX_NAMES_RU)

    overall = plot_data["sex_ru"].value_counts().rename_axis("sex").reset_index(name="count")
    overall["percentage"] = overall["count"] / len(plot_data) * 100

    class_percentages = pd.crosstab(
        plot_data["dx"], plot_data["sex_ru"], normalize="index"
    ).mul(100).reindex(CLASS_ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [0.85, 1.35]})
    bars = axes[0].bar(overall["sex"], overall["count"], color=["#4C78A8", "#F58518", "#BAB0AC"])
    axes[0].set_title("Общее распределение")
    axes[0].set_xlabel("Пол")
    axes[0].set_ylabel("Количество изображений")
    for bar, percentage in zip(bars, overall["percentage"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    sns.heatmap(
        class_percentages,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={"label": "% внутри класса"},
        ax=axes[1],
    )
    axes[1].set_title("Соотношение полов внутри классов")
    axes[1].set_xlabel("Пол")
    axes[1].set_ylabel("Диагностический класс")

    fig.suptitle("Распределение изображений HAM10000 по полу", fontsize=17)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sex_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_localization_analysis(metadata: pd.DataFrame) -> None:
    localization = metadata["localization"].fillna("unknown")
    counts = localization.value_counts(ascending=True)
    labels = [LOCALIZATION_NAMES_RU.get(value, value) for value in counts.index]

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(labels, counts.values, color="#59A14F")
    ax.set_title("Распределение изображений HAM10000 по локализации")
    ax.set_xlabel("Количество изображений")
    ax.set_ylabel("Локализация новообразования")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_width() + 12,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({count / len(metadata) * 100:.1f}%)",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "localization_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_tables(metadata: pd.DataFrame) -> None:
    age_summary = (
        metadata.groupby("dx", sort=False)["age"]
        .agg(
            available_count="count",
            mean_age="mean",
            median_age="median",
            std_age="std",
            min_age="min",
            max_age="max",
        )
        .reindex(CLASS_ORDER)
        .reset_index()
    )
    missing_age = metadata.groupby("dx")["age"].apply(lambda values: int(values.isna().sum()))
    age_summary["missing_age_count"] = age_summary["dx"].map(missing_age)
    age_summary.insert(1, "class_name_ru", age_summary["dx"].map(CLASS_NAMES_RU))

    sex_table = (
        metadata.assign(sex=metadata["sex"].fillna("unknown"))
        .groupby(["dx", "sex"])
        .size()
        .rename("image_count")
        .reset_index()
    )
    sex_table["within_class_percentage"] = sex_table.groupby("dx")["image_count"].transform(
        lambda counts: counts / counts.sum() * 100
    )
    sex_table["sex_ru"] = sex_table["sex"].map(SEX_NAMES_RU)

    localization_table = (
        metadata.assign(localization=metadata["localization"].fillna("unknown"))
        .groupby("localization")
        .size()
        .rename("image_count")
        .reset_index()
        .sort_values("image_count", ascending=False)
    )
    localization_table["percentage"] = localization_table["image_count"] / len(metadata) * 100
    localization_table["localization_ru"] = localization_table["localization"].map(
        LOCALIZATION_NAMES_RU
    )

    overview = pd.DataFrame(
        [
            ("age_available", int(metadata["age"].notna().sum())),
            ("age_missing", int(metadata["age"].isna().sum())),
            ("mean_age", float(metadata["age"].mean())),
            ("median_age", float(metadata["age"].median())),
            ("minimum_age", float(metadata["age"].min())),
            ("maximum_age", float(metadata["age"].max())),
            ("male_images", int(metadata["sex"].eq("male").sum())),
            ("female_images", int(metadata["sex"].eq("female").sum())),
            ("unknown_sex_images", int(metadata["sex"].eq("unknown").sum())),
            ("localization_categories", int(metadata["localization"].nunique(dropna=True))),
        ],
        columns=["metric", "value"],
    )

    tables = {
        "age_summary_by_class.csv": age_summary,
        "sex_distribution_by_class.csv": sex_table,
        "localization_distribution.csv": localization_table,
        "metadata_overview.csv": overview,
    }
    for filename, table in tables.items():
        table.to_csv(METRICS_DIR / filename, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {dataset_dir}")
    if args.samples_per_class < 1:
        raise ValueError("Количество примеров каждого класса должно быть положительным.")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    metadata = pd.read_csv(find_metadata(dataset_dir))
    image_index = build_image_index(dataset_dir)

    print("Формирование сетки примеров...")
    save_sample_grid(metadata, image_index, args.samples_per_class, args.seed)
    print("Анализ возраста...")
    save_age_analysis(metadata)
    print("Анализ пола...")
    save_sex_analysis(metadata)
    print("Анализ локализации...")
    save_localization_analysis(metadata)
    save_tables(metadata)

    print("\nСозданы графики:")
    for filename in (
        "sample_grid_by_class.png",
        "age_analysis.png",
        "sex_analysis.png",
        "localization_distribution.png",
    ):
        print(FIGURES_DIR / filename)
    print(f"\nТаблицы сохранены в: {METRICS_DIR}")


if __name__ == "__main__":
    main()
