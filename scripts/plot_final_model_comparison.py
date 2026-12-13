from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "final_comparison"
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

metrics = ["Accuracy", "Macro-F1", "Balanced\naccuracy", "Recall\nмеланомы"]

# Experiment 2: одна общая внешняя выборка для пары before/after.
exp2_before = np.array([0.5152633345, 0.3777778878, 0.4495639855, 0.3108298172]) * 100
exp2_after = np.array([0.6749412949, 0.5192515752, 0.5362715830, 0.5583684951]) * 100
exp2_loss = np.array([1.8277492443, 1.1132285490])

# Experiment 3: новая общая final test выборка для пары before/after.
exp3_before = np.array([0.5241610738, 0.3822621546, 0.4106370150, 0.4117647059]) * 100
exp3_after = np.array([0.6543624161, 0.4773208979, 0.4794641721, 0.6222910217]) * 100
exp3_loss = np.array([1.8495508463, 1.1417778607])

blue = "#2878B5"
grey = "#9AA7B8"
orange = "#E68635"
green = "#3A9D78"
dark = "#23364A"


def comparison_panel(axis, before, after, title):
    x = np.arange(len(metrics))
    width = 0.36
    old = axis.bar(x - width / 2, before, width, color=grey, label="Исходная модель")
    new = axis.bar(x + width / 2, after, width, color=blue, label="После дообучения")
    axis.set_xticks(x, metrics)
    axis.set_ylim(0, 82)
    axis.set_ylabel("Значение, %")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, loc="upper left")
    axis.bar_label(old, fmt="%.1f", padding=2, fontsize=8)
    axis.bar_label(new, fmt="%.1f", padding=2, fontsize=8)
    for index, gain in enumerate(after - before):
        axis.text(index + width / 2, after[index] - 5, f"+{gain:.1f}", ha="center", va="center",
                  fontsize=8, color="white", fontweight="bold")


fig = plt.figure(figsize=(17, 11))
grid = fig.add_gridspec(2, 6, height_ratios=[1, 0.86], hspace=0.36, wspace=0.65)

ax1 = fig.add_subplot(grid[0, :3])
comparison_panel(ax1, exp2_before, exp2_after, "A. Experiment 2 — внешний ISIC test")

ax2 = fig.add_subplot(grid[0, 3:])
comparison_panel(ax2, exp3_before, exp3_after, "B. Experiment 3 — независимый ISIC final test")

# Loss: ниже — лучше.
ax3 = fig.add_subplot(grid[1, :2])
x = np.arange(2)
width = 0.34
old = ax3.bar(x - width / 2, [exp2_loss[0], exp3_loss[0]], width, color=grey, label="До")
new = ax3.bar(x + width / 2, [exp2_loss[1], exp3_loss[1]], width, color=blue, label="После")
ax3.set_xticks(x, ["Experiment 2", "Experiment 3"])
ax3.set_ylim(0, 2.15)
ax3.set_ylabel("Cross-entropy loss")
ax3.set_title("C. Снижение функции потерь")
ax3.grid(axis="y", alpha=0.2)
ax3.legend(frameon=False)
ax3.bar_label(old, fmt="%.3f", padding=3, fontsize=9)
ax3.bar_label(new, fmt="%.3f", padding=3, fontsize=9)
for index, reduction in enumerate((1 - np.array([exp2_loss[1], exp3_loss[1]]) / np.array([exp2_loss[0], exp3_loss[0]])) * 100):
    ax3.text(index + width / 2, 0.18, f"−{reduction:.1f}%", ha="center", color="white", fontsize=9, fontweight="bold")

# Сравнение прироста: корректно сопоставлять именно delta, так как test-наборы различаются.
ax4 = fig.add_subplot(grid[1, 2:4])
x = np.arange(len(metrics))
width = 0.36
gain2 = exp2_after - exp2_before
gain3 = exp3_after - exp3_before
bars2 = ax4.bar(x - width / 2, gain2, width, color=orange, label="Experiment 2")
bars3 = ax4.bar(x + width / 2, gain3, width, color=green, label="Experiment 3")
ax4.set_xticks(x, ["Acc", "F1", "Bal.acc", "Mel recall"])
ax4.set_ylabel("Прирост, п.п.")
ax4.set_ylim(0, 29)
ax4.set_title("D. Прирост относительно baseline")
ax4.grid(axis="y", alpha=0.2)
ax4.legend(frameon=False)
ax4.bar_label(bars2, fmt="+%.1f", padding=2, fontsize=8)
ax4.bar_label(bars3, fmt="+%.1f", padding=2, fontsize=8)

# Главное доказательство пользы третьего шага: чувствительность меланомы после калибровки.
ax5 = fig.add_subplot(grid[1, 4:])
mel_stages = [exp3_before[3], exp3_after[3], 87.9257]
stage_labels = ["Baseline", "Дообучение", "+ калибровка"]
bars = ax5.bar(np.arange(3), mel_stages, color=[grey, blue, orange], width=0.62)
ax5.axhspan(85, 90, color=green, alpha=0.16, label="Цель 85–90%")
ax5.set_xticks(np.arange(3), stage_labels)
ax5.set_ylim(0, 102)
ax5.set_ylabel("Чувствительность, %")
ax5.set_title("E. Меланома: эффект каждого шага")
ax5.grid(axis="y", alpha=0.2)
ax5.legend(frameon=False, loc="upper left")
ax5.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)

fig.suptitle("Динамика качества EfficientNet-B0: исходная модель → дообучение → калибровка",
             fontsize=17, fontweight="bold", y=0.985)
fig.text(
    0.5,
    0.015,
    "Experiment 2 и Experiment 3 имеют разные тестовые выборки; прямое сравнение выполнено внутри каждого эксперимента, между экспериментами — по приросту относительно baseline.",
    ha="center",
    fontsize=9,
    color="#4A5563",
)
fig.savefig(OUTPUT / "01_model_evolution_dashboard.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTPUT / "01_model_evolution_dashboard.svg", bbox_inches="tight")
plt.close(fig)


# Детальная итоговая диаграмма фиксированных порогов на final test Experiment 3.
classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
sensitivity = np.array([0.831461, 0.809701, 0.882353, 1.0, 0.879257, 0.841600, 0.588235]) * 100
specificity = np.array([0.764454, 0.895254, 0.652206, 0.752542, 0.593830, 0.835838, 0.967413]) * 100
precision = np.array([0.183168, 0.628986, 0.225000, 0.039474, 0.374670, 0.787425, 0.172414]) * 100
f1 = np.array([0.300203, 0.707993, 0.358566, 0.075949, 0.525439, 0.813612, 0.266667]) * 100

fig, axes = plt.subplots(2, 1, figsize=(13.5, 10), sharex=True)
x = np.arange(len(classes))
width = 0.36
first = axes[0].bar(x - width / 2, sensitivity, width, color=orange, label="Чувствительность")
second = axes[0].bar(x + width / 2, specificity, width, color=green, label="Специфичность")
axes[0].axhspan(85, 90, color=blue, alpha=0.10, label="Цель 85–90%")
axes[0].set_ylim(0, 108); axes[0].set_ylabel("Значение, %")
axes[0].set_title("A. Чувствительность и специфичность")
axes[0].grid(axis="y", alpha=0.2); axes[0].legend(frameon=False, ncol=3)
axes[0].bar_label(first, fmt="%.1f", padding=2, fontsize=8)
axes[0].bar_label(second, fmt="%.1f", padding=2, fontsize=8)

first = axes[1].bar(x - width / 2, precision, width, color="#8E6BBE", label="Precision")
second = axes[1].bar(x + width / 2, f1, width, color=dark, label="F1-score")
axes[1].set_ylim(0, 108); axes[1].set_ylabel("Значение, %")
axes[1].set_title("B. Цена высокой чувствительности: Precision и F1")
axes[1].grid(axis="y", alpha=0.2); axes[1].legend(frameon=False)
axes[1].bar_label(first, fmt="%.1f", padding=2, fontsize=8)
axes[1].bar_label(second, fmt="%.1f", padding=2, fontsize=8)
axes[1].set_xticks(x, classes)

fig.suptitle("Experiment 3: метрики фиксированных порогов на независимом final test",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.965))
fig.savefig(OUTPUT / "02_final_threshold_metrics_by_class.png", dpi=300, bbox_inches="tight")
fig.savefig(OUTPUT / "02_final_threshold_metrics_by_class.svg", bbox_inches="tight")
plt.close(fig)

print(OUTPUT)
