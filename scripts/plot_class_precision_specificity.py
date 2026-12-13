"""Plot class precision and one-vs-rest specificity from saved test results."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports/test_evaluation'


def main():
    metrics = pd.read_csv(OUTPUT / 'test_metrics_by_class.csv')
    names = {
        'akiec': 'Актинические кератозы /\nинтраэпителиальная карцинома',
        'bcc': 'Базальноклеточная\nкарцинома',
        'bkl': 'Доброкачественные\nкератозы',
        'df': 'Дерматофиброма',
        'mel': 'Меланома',
        'nv': 'Меланоцитарные\nневусы',
        'vasc': 'Сосудистые\nобразования',
    }
    plt.rcParams['font.family'] = 'DejaVu Sans'
    for column, title, formula, color in (
        ('recall', 'Чувствительность по классам',
         'Sensitivity (recall) = TP / (TP + FN). Доля распознанных изображений среди всех изображений данного класса.', '#3979AE'),
        ('precision', 'Точность (precision) по классам',
         'Precision = TP / (TP + FP). Доля верных ответов среди предсказаний данного класса.', '#3979AE'),
        ('specificity', 'Специфичность по классам',
         'Specificity = TN / (TN + FP). Каждый класс сравнивается со всеми остальными.', '#208879'),
    ):
        values = metrics[column].to_numpy() * 100
        fig, axis = plt.subplots(figsize=(13, 6.5))
        bars = axis.bar(range(len(metrics)), values, color=color, width=.65)
        axis.set_ylim(0, 105)
        axis.set_yticks(range(0, 101, 20))
        axis.set_ylabel('Значение, %', fontsize=12)
        axis.set_xticks(range(len(metrics)),
            [f'{code}\n{names[code]}' for code in metrics.class_code], fontsize=9)
        axis.set_title(f'{title}\nТестовая выборка HAM10000: 1 502 изображения', fontsize=15, pad=18)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.25)
        axis.spines[['top', 'right']].set_visible(False)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width()/2, value + 1,
                f'{value:.2f}%'.replace('.', ','), ha='center', va='bottom', fontsize=11)
        fig.text(.5, .025, formula, ha='center', fontsize=10)
        fig.tight_layout(rect=(0, .07, 1, 1))
        for extension in ('png', 'svg'):
            destination = OUTPUT / f'test_{column}_by_class.{extension}'
            fig.savefig(destination, dpi=300)
            print(destination)
        plt.close(fig)


if __name__ == '__main__':
    main()
