from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','svg.fonttype':'none'})
classes=['akiec','bcc','bkl','df','mel','nv','vasc']
fmt=lambda n: f'{int(n):,}'.replace(',',' ')
def make(folder, files, labels, title, note, name):
    frames=[pd.read_csv(ROOT/'models'/folder/f) for f in files]
    fig,(ax,hx)=plt.subplots(1,2,figsize=(18,8),gridspec_kw={'width_ratios':[1.1,1.25]})
    fig.subplots_adjust(left=.07,right=.96,bottom=.24,top=.80,wspace=.27)
    fig.suptitle(title,fontsize=23,y=.97,weight='bold')
    fig.text(.5,.902,'ISIC 2019: 25 331 − 10 015 снимков HAM10000 − 431 снимок SCC = 14 885 изображений',ha='center',fontsize=13)
    x=np.arange(len(frames)); totals=np.array([len(f) for f in frames]); ham=np.array([f.source.str.startswith('HAM10000').sum() for f in frames]); isic=totals-ham
    ax.bar(x,isic,color='#2878AD',width=.64,label='ISIC 2019',zorder=3)
    ax.bar(x,ham,bottom=isic,color='#E59B32',width=.64,label='HAM10000',zorder=3)
    for i,(a,b,t) in enumerate(zip(isic,ham,totals)):
        ax.text(i,t+max(totals)*.025,fmt(t),ha='center',va='bottom',fontsize=16,weight='bold')
        if a and b:
            ax.text(i,a/2,fmt(a),ha='center',va='center',color='white',fontsize=14)
            ax.text(i,a+b/2,fmt(b),ha='center',va='center',color='#171717',fontsize=14)
    ax.set_ylim(0,max(totals)*1.20); ax.set_xticks(x,labels,fontsize=11)
    ax.set_ylabel('Количество изображений',fontsize=14);ax.set_title('Размеры и состав выборок',fontsize=17,pad=15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:fmt(v)))
    ax.grid(axis='y',color='#dce2e7',zorder=0);ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper right',fontsize=11,frameon=False)
    values=np.array([f.dx.value_counts().reindex(classes,fill_value=0).values/len(f)*100 for f in frames]).T
    im=hx.imshow(values,cmap='Blues',vmin=0,vmax=70,aspect='auto')
    for r in range(7):
        for c in range(len(frames)):
            hx.text(c,r,f'{values[r,c]:.2f}'.replace('.',','),ha='center',va='center',fontsize=16,color='white' if values[r,c]>40 else '#111111',weight='bold')
    hx.set_yticks(range(7),classes,fontsize=14);hx.set_xticks(range(len(frames)),labels,fontsize=11)
    hx.tick_params(length=0,pad=10);hx.spines[:].set_visible(False)
    hx.set_title('Доли классов внутри каждой выборки, %',fontsize=17,pad=15)
    cb=fig.colorbar(im,ax=hx,fraction=.03,pad=.035);cb.ax.tick_params(labelsize=11);cb.outline.set_visible(False)
    fig.text(.5,.085,note,ha='center',va='center',fontsize=12,linespacing=1.6)
    for ext in ['png','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=320,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    print(name,totals.tolist())
make('model_2_finetuned',['combined_train.csv','ham_validation.csv','new_external_test.csv'],['Обучение','Выбор\nмодели','Итоговый\nтест'],'Подготовка данных для дообучения',
     'ISIC 2019 разделён по идентификаторам образований в пропорции 80/20 %.\nОбучение: 11 904 ISIC + 6 981 HAM = 18 885. Выбор модели: 1 532 HAM. Тест: 2 981 ISIC.', 'isic2019_finetune_split_distribution')
make('model_3_calibrated',['combined_train.csv','isic_validation.csv','isic_calibration.csv','isic_final_test.csv'],['Обучение','Выбор\nмодели','Настройка\nпорогов','Итоговый\nтест'],'Подготовка данных для дообучения с настройкой порогов',
     'ISIC 2019 разделён по идентификаторам образований в пропорции 60/15/15/10 %.\nОбучение: 8 952 ISIC + 6 981 HAM = 15 933. Остальные выборки состоят только из ISIC 2019.', 'isic2019_calibrated_split_distribution')
