from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "reports" / "experiment_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Итоговая внешняя выборка ISIC 2019.
overall_names = ["Accuracy", "Macro-F1", "Balanced\naccuracy", "Recall\nмеланомы"]
baseline = np.array([0.5152633345, 0.3777778878, 0.4495639855, 0.3108298172]) * 100
improved = np.array([0.6749412949, 0.5192515752, 0.5362715830, 0.5583684951]) * 100

classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
recall = np.array([0.390244, 0.811951, 0.468278, 0.346154, 0.558368, 0.790017, 0.388889]) * 100
specificity = np.array([0.961306, 0.914179, 0.933962, 0.992893, 0.914978, 0.865311, 0.993588]) * 100

fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4), gridspec_kw={"width_ratios": [1, 1.35]})
fig.patch.set_facecolor("white")

# Панель A: сравнение моделей.
ax = axes[0]
x = np.arange(len(overall_names))
width = 0.36
bars_old = ax.bar(x - width / 2, baseline, width, label="Исходная модель", color="#9AA7B8")
bars_new = ax.bar(x + width / 2, improved, width, label="После дообучения", color="#2878B5")
ax.set_title("A. Результаты на внешней выборке")
ax.set_ylabel("Значение, %")
ax.set_xticks(x, overall_names)
ax.set_ylim(0, 80)
ax.grid(axis="y", alpha=0.22)
ax.legend(frameon=False, loc="upper left")
for bars in (bars_old, bars_new):
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
for index, gain in enumerate(improved - baseline):
    ax.text(index + width / 2, improved[index] - 5.0, f"+{gain:.1f}",
            ha="center", va="center", fontsize=9, color="white", fontweight="bold")

# Панель B: показатели по классам улучшенной модели.
ax = axes[1]
x = np.arange(len(classes))
bars_recall = ax.bar(x - width / 2, recall, width, label="Чувствительность", color="#E68635")
bars_spec = ax.bar(x + width / 2, specificity, width, label="Специфичность", color="#3A9D78")
ax.set_title("B. Улучшенная модель: показатели по классам")
ax.set_ylabel("Значение, %")
ax.set_xticks(x, classes)
ax.set_ylim(0, 112)
ax.grid(axis="y", alpha=0.22)
ax.legend(frameon=False, ncol=2, loc="upper center")
ax.bar_label(bars_recall, fmt="%.1f", padding=2, fontsize=8, rotation=90)
ax.bar_label(bars_spec, fmt="%.1f", padding=2, fontsize=8, rotation=90)

fig.suptitle(
    "Сравнение EfficientNet-B0 до и после дообучения на новых данных ISIC 2019",
    fontsize=15,
    fontweight="bold",
    y=0.99,
)
fig.text(
    0.5,
    0.015,
    "Внешняя тестовая выборка: 20% новых, не входящих в HAM10000 изображений, разделённых по lesion_id",
    ha="center",
    fontsize=9,
    color="#4A5563",
)
fig.tight_layout(rect=(0, 0.045, 1, 0.95))

png_path = OUTPUT / "efficientnet_b0_before_after_comparison.png"
svg_path = OUTPUT / "efficientnet_b0_before_after_comparison.svg"
fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(svg_path, bbox_inches="tight")
plt.close(fig)

print(png_path)
print(svg_path)
