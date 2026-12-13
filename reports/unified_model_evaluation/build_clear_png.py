from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parent
OUT=ROOT/'reports/chapter_3_png'
OUT.mkdir(exist_ok=True)
CODES=['akiec','bcc','bkl','df','mel','nv','vasc']
LABELS=['Актинический кератоз /\nинтраэпителиальная карцинома (akiec)', 'Базальноклеточная карцинома (bcc)', 'Доброкачественные кератозоподобные\nобразования (bkl)', 'Дерматофиброма (df)', 'Меланома (mel)', 'Меланоцитарные невусы (nv)', 'Сосудистые образования (vasc)', 'СРЕДНЕЕ ПО СЕМИ КЛАССАМ']
TITLES=['Модель 1 — исходная','Модель 2 — после дообучения','Модель 3 — после настройки порогов']
DATA=['HAM10000: 1502 тестовых изображения','ISIC 2019: 2981 тестовое изображение','ISIC 2019: 1490 итоговых тестовых изображений']
BLUE='#2563A6'; ORANGE='#D37A28'; INK='#26374A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CCD4DC'})
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
for i in range(3):
    rows=read(SOURCE/f'model_{i+1}_evaluation_metrics.csv')
    fig,ax=plt.subplots(figsize=(11.3,6.5))
    fig.subplots_adjust(left=.36,right=.96,top=.78,bottom=.10)
    fig.text(.04,.945,TITLES[i],fontsize=18,weight='bold')
    fig.text(.04,.895,DATA[i],fontsize=12,color='#5A6878')
    y=np.arange(8);ax.axhspan(6.55,7.48,color='#EDF2F7')
    for key,offset,color,label in [('sensitivity',-.19,BLUE,'Чувствительность — выявление своего класса'),('specificity',.19,ORANGE,'Специфичность — исключение других классов')]:
        vals=[float(r[key])*100 for r in rows]
        bars=ax.barh(y+offset,vals,height=.32,color=color,label=label,zorder=3)
        ax.bar_label(bars,labels=[f'{v:.1f} %'.replace('.',',') for v in vals],padding=4,fontsize=10)
    ax.set_yticks(y,LABELS,fontsize=10)
    ax.set_ylim(7.55,-.6);ax.set_xlim(0,114)
    ax.set_xticks([0,20,40,60,80,100]);ax.set_xlabel('Доля изображений, %')
    ax.grid(axis='x',color='#E6EBF0');ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=10)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.035,.858),ncol=1,frameon=False,fontsize=10)
    fig.savefig(OUT/f'figure_3_{i+1}_model_{i+1}_sensitivity_specificity.png',dpi=220,facecolor='white')
    plt.close(fig)

paths=[ROOT/'reports/test_evaluation/test_predictions.csv',ROOT/'models/model_2_finetuned/improved_external_predictions.csv',ROOT/'models/model_3_calibrated/final_test_probabilities.csv']
colors=['#A47727','#298552','#8A5DA8','#3C97AC','#D24A43','#3F6DBC','#AD7396']
for i,path in enumerate(paths):
    rows=read(path);fig,ax=plt.subplots(figsize=(8.7,5.6))
    fig.subplots_adjust(left=.10,right=.69,top=.78,bottom=.13)
    fig.text(.10,.935,TITLES[i]+': ROC-кривые',fontsize=16,weight='bold')
    fig.text(.10,.875,DATA[i],fontsize=11,color='#5A6878')
    curves=[];aucs=[]
    for code,color in zip(CODES,colors):
        y=np.array([r['dx']==code for r in rows]);s=np.array([float(r['score_'+code]) for r in rows])
        fpr,tpr,_=roc_curve(y,s,drop_intermediate=False)
        auc=roc_auc_score(y,s);curves.append((fpr,tpr));aucs.append(auc)
        ax.plot(fpr,tpr,lw=1.4,color=color,label=f'{code}    {auc:.3f}'.replace('.',','))
    grid=np.unique(np.concatenate([x for x,y in curves]))
    avg=np.mean([np.interp(grid,x,y) for x,y in curves],axis=0)
    ax.plot(grid,avg,color=INK,lw=2.8,label=('Среднее    %.3f'%np.mean(aucs)).replace('.',','))
    ax.plot([0,1],[0,1],color='#B8C2CB',ls='--',lw=1)
    ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.set_xlabel('1 − специфичность');ax.set_ylabel('Чувствительность')
    ax.grid(color='#E6EBF0')
    ax.legend(title='Класс / ROC-AUC',loc='center left',bbox_to_anchor=(1.035,.5),frameon=False,fontsize=10)
    fig.savefig(OUT/f'roc_model_{i+1}.png',dpi=220,facecolor='white');plt.close(fig)
print(OUT)
