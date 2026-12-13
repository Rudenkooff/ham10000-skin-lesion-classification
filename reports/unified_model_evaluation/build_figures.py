from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CODES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
NAMES = ['Актинический кератоз /\nинтраэпителиальная карцинома', 'Базальноклеточная\nкарцинома', 'Доброкачественные\nкератозоподобные образования', 'Дерматофиброма', 'Меланома', 'Меланоцитарные невусы', 'Сосудистые образования']
BLUE, GREEN = '#2563A6', '#27836C'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#BCC5CF', 'text.color':'#202E3D', 'axes.labelcolor':'#202E3D', 'svg.fonttype':'none'})

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

configs = [
    (1, 'Исходная модель', 'HAM10000', ROOT/'reports/test_evaluation/test_predictions.csv', ROOT/'reports/test_evaluation/test_metrics_by_class.csv', None),
    (2, 'Модель после дообучения', 'ISIC 2019 · тест эксперимента 2', ROOT/'models/model_2_finetuned/improved_external_predictions.csv', ROOT/'models/model_2_finetuned/improved_external_metrics_by_class.csv', None),
    (3, 'Дообученная модель с настроенными порогами', 'ISIC 2019 · итоговый тест эксперимента 3', ROOT/'models/model_3_calibrated/final_test_probabilities.csv', ROOT/'models/model_3_calibrated/fixed_thresholds_final_test.csv', ROOT/'models/model_3_calibrated/class_thresholds_calibration.csv')
]
summary = []
for num, title, dataset, pred_path, reference_path, thresholds_path in configs:
    rows = read(pred_path)
    actual = np.array([r['dx'] for r in rows])
    scores = np.array([[float(r['score_'+c]) for c in CODES] for r in rows])
    assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1, atol=1e-5)
    if thresholds_path:
        thresh_rows = {r['class']:r for r in read(thresholds_path)}
        thresholds = np.array([float(thresh_rows[c]['threshold']) for c in CODES])
        decisions = scores >= thresholds
        rule = 'Чувствительность и специфичность: фиксированные пороги калибровочной выборки'
    else:
        decisions = scores.argmax(axis=1)[:, None] == np.arange(7)[None, :]
        rule = 'Чувствительность и специфичность: выбор класса по максимальной оценке'
    references = {r.get('class', r.get('class_code')):r for r in read(reference_path)}
    metrics, curves = [], []
    for k, code in enumerate(CODES):
        truth, decision = actual == code, decisions[:, k]
        tp = int((truth & decision).sum()); fn = int((truth & ~decision).sum())
        fp = int((~truth & decision).sum()); tn = int((~truth & ~decision).sum())
        sens, spec = tp/(tp+fn), tn/(tn+fp)
        ref = references[code]
        assert abs(sens-float(ref.get('sensitivity', ref.get('recall')))) < 1e-9
        assert abs(spec-float(ref['specificity'])) < 1e-9
        fpr, tpr, _ = roc_curve(truth, scores[:, k], drop_intermediate=False)
        auc = roc_auc_score(truth, scores[:, k])
        curves.append((fpr,tpr))
        metrics.append(dict(model=num, class_code=code, support=int(truth.sum()), sensitivity=sens, specificity=spec, roc_auc=auc, tp=tp, fn=fn, fp=fp, tn=tn))
    macro_sens = np.mean([m['sensitivity'] for m in metrics])
    macro_spec = np.mean([m['specificity'] for m in metrics])
    macro_auc = np.mean([m['roc_auc'] for m in metrics])
    # Average the seven empirical ROC functions on their combined FPR grid.
    grid = np.unique(np.concatenate([c[0] for c in curves]))
    macro_tpr = np.mean([np.interp(grid, x, y) for x,y in curves], axis=0)
    fig = plt.figure(figsize=(15, 11.8), facecolor='white')
    gs = fig.add_gridspec(3,4, height_ratios=[1.0,1,1], left=.065,right=.97,top=.855,bottom=.105,hspace=.64,wspace=.35)
    fig.suptitle(f'Модель {num}. {title}', x=.065, y=.972, ha='left',fontsize=20,weight='bold')
    fig.text(.065,.933,f'{dataset} · {len(rows):,} изображений'.replace(',', ' '),fontsize=12,color='#536578')
    fig.text(.065,.906,rule,fontsize=10.5,color='#536578')
    ax = fig.add_subplot(gs[0,:]); x = np.arange(8)
    sensitivity = np.array([m['sensitivity'] for m in metrics]+[macro_sens])*100
    specificity = np.array([m['specificity'] for m in metrics]+[macro_spec])*100
    ax.axvspan(6.55,7.45,color='#F0F3F7',zorder=0)
    for values,shift,color,label in [(sensitivity,-.21,BLUE,'Чувствительность'),(specificity,.21,GREEN,'Специфичность')]:
        bars=ax.bar(x+shift,values,.35,color=color,label=label,zorder=3)
        ax.bar_label(bars,labels=[f'{v:.1f}'.replace('.',',') for v in values],padding=4,fontsize=9)
    ax.set_xticks(x,CODES+['Среднее\nпо классам']); ax.set_ylim(0,114)
    ax.set_yticks([0,25,50,75,100]); ax.set_ylabel('Значение, %')
    ax.grid(axis='y',color='#E6EBF0',zorder=0)
    ax.legend(loc='upper left',bbox_to_anchor=(0,1.15),ncol=2,frameon=False)
    for k in range(8):
        a=fig.add_subplot(gs[1+k//4,k%4])
        if k<7:
            xx,yy=curves[k]; auc=metrics[k]['roc_auc']
            heading=f'{CODES[k]} · {NAMES[k]}'
            point=(1-metrics[k]['specificity'],metrics[k]['sensitivity'])
        else:
            xx,yy=grid,macro_tpr; auc=macro_auc; heading='Среднее по семи классам\nМакроусреднение'; point=None
        a.plot([0,1],[0,1],color='#ADB8C4',ls='--',lw=1)
        a.plot(xx,yy,color=BLUE,lw=1.8)
        if thresholds_path and point:
            a.scatter(*point,color=GREEN,s=32,zorder=5)
        a.text(.96,.06,f'AUC = {auc:.4f}'.replace('.',','),transform=a.transAxes,ha='right',fontsize=11,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
        a.set_title(heading,loc='left',fontsize=9.4,pad=10)
        a.set_xlim(0,1);a.set_ylim(0,1.02)
        a.set_xticks([0,.5,1]); a.set_yticks([0,.5,1])
        a.set_xlabel('1 − специфичность',fontsize=9);a.set_ylabel('Чувствительность',fontsize=9)
        a.grid(color='#E6EBF0',lw=.7)
    fig.text(.065,.057,'Средние показатели рассчитаны с равным весом семи классов; AUC среднего — среднее семи AUC.',fontsize=10,color='#536578')
    note='Тестовые выборки моделей различаются: рисунки не задают прямого рейтинга моделей.'
    if thresholds_path: note+=' Зелёная точка — выбранный порог.'
    fig.text(.065,.032,note,fontsize=10,color='#536578')
    stem=f'model_{num}_evaluation'
    for ext in ['png','svg','pdf']:
        fig.savefig(OUT/f'{stem}.{ext}',dpi=220,facecolor='white')
    plt.close(fig)
    metrics.append(dict(model=num,class_code='macro',support=len(rows),sensitivity=macro_sens,specificity=macro_spec,roc_auc=macro_auc))
    with (OUT/f'{stem}_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    summary.append(dict(model=num,test_images=len(rows),macro_sensitivity=macro_sens,macro_specificity=macro_spec,macro_roc_auc=macro_auc,source=str(pred_path),rule=rule))
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
