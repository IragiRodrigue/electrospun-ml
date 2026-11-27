"""Paper figures restricted to one regression dataset, N236; historical audits remain archived."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from sklearn.metrics import r2_score,mean_absolute_error
from core import ROOT,MODELS

FIG=ROOT/'02_Figures';QA=ROOT/'_qa';QA.mkdir(exist_ok=True)
RES=ROOT/'04_Results';captions=json.loads((RES/'figure_captions.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
def save(fig,name,caption):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight')
    fig.savefig(QA/(name+'_preview.png'),dpi=110,bbox_inches='tight');plt.close(fig);captions[name]=caption

data=pd.read_excel(ROOT/'06_Data/dataset_236_plus44.xlsx')
metrics=pd.read_csv(RES/'regression_fixed_24.csv').query("dataset=='N236'")
pred=pd.read_csv(RES/'regression_predictions_24.csv').query("dataset=='N236' and model=='ETR' and split=='80/20'")
fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
axes[0].hist(data.diameter_nm,bins=np.arange(0,3801,200),color='#276B8E',edgecolor='white')
axes[0].set(xlabel='Observed diameter (nm)',ylabel='Number of observations',title='Retained dataset · N236')
axes[1].boxplot(data.diameter_nm,orientation='horizontal',widths=.45);axes[1].set(xlabel='Observed diameter (nm)',yticks=[1],yticklabels=['N236'],title='Median, quartiles and tail observations')
save(fig,'Figure_2_distributions','Observed diameter distribution of the single retained 236-record regression dataset. Histogram counts use 200 nm bins. The boxplot shows the median, quartiles, whiskers and individual tail observations. The three evaluation ratios partition this same dataset.')

fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
for ax,(key,title) in zip(axes,[('CV_R2','Training-only OOF R²'),('Test_R2','Test R²')]):
    arr=metrics.pivot(index='model',columns='split',values=key).loc[MODELS,['80/20','70/30','75/25']].to_numpy()
    im=ax.pcolormesh(arr,cmap='YlGnBu',vmin=.35,vmax=.95,edgecolors='white',linewidth=.8)
    ax.set_xticks(np.arange(3)+.5,['80/20','70/30','75/25']);ax.set_yticks(np.arange(7)+.5,[m.replace('_',' ') for m in MODELS]);ax.invert_yaxis();ax.set_title(title)
    for y in range(7):
        for x in range(3):ax.text(x+.5,y+.5,f'{arr[y,x]:.3f}',ha='center',va='center',color='white' if arr[y,x]>.76 else '#102b3b',fontsize=9)
    colorbar=fig.colorbar(im,ax=ax,label='R²',fraction=.04);colorbar.solids.set_rasterized(False)
save(fig,'Figure_3_benchmark','Seven fixed-parameter regressors evaluated on the same N236 dataset using 24 inputs and three train–test ratios. Left: pooled five-fold training-only out-of-fold R². Right: test R². The partitions do not constitute independent experimental datasets; historical response-informed selection limits generalization claims.')

fig,axes=plt.subplots(2,2,figsize=(8.7,7.3),layout='constrained')
for j,role in enumerate(['CV','Test']):
    d=pred[pred.role==role];ax=axes[0,j]
    color=['#276B8E','#D68942'][j]
    ax.scatter(d.actual_nm,d.prediction_nm,s=25,alpha=.75,color=color,edgecolors='white',linewidth=.4)
    ax.plot([0,3800],[0,3800],'--',color='#677985',linewidth=1)
    ax.set(xlim=(0,3800),ylim=(0,3800),xlabel='Observed diameter (nm)',ylabel='Predicted diameter (nm)',title=f'N236 · {"OOF" if role=="CV" else "Test"} · n={len(d)}')
    ax.text(.04,.95,f'R² = {r2_score(d.actual_nm,d.prediction_nm):.3f}\nMAE = {mean_absolute_error(d.actual_nm,d.prediction_nm):.1f} nm',transform=ax.transAxes,va='top')
    ax=axes[1,j];ax.scatter(d.actual_nm,d.prediction_nm-d.actual_nm,s=25,alpha=.75,color=color,edgecolors='white',linewidth=.4)
    ax.axhline(0,linestyle='--',color='#677985',linewidth=1);ax.set(xlabel='Observed diameter (nm)',ylabel='Prediction − observation (nm)',title='Residual distribution',xlim=(0,3800),ylim=(-3200,1600))
save(fig,'Figure_4_selection_audit','ETR parity and residual plots for the single retained N236 dataset at 80/20. OOF predictions cover the 188 TRAIN observations; test predictions cover the 48 held-out observations. The upper dashed lines indicate identity; the lower dashed lines indicate zero residual. These evaluations remain conditional on historical cohort selection.')

# Workflow keeps classification eligibility explicit until its cohort is finalized.
fig,ax=plt.subplots(figsize=(10,5.6));ax.set(xlim=(0,10),ylim=(0,5.6));ax.axis('off')
def box(x,y,w,h,text):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.10',facecolor='#edf4f6',edgecolor='#95aeb9',linewidth=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color='#516e7b'))
box(.2,4.2,2.7,1,'Source archive selection\n192-record base + 44 additions\nResponse-informed criteria')
box(3.65,4.2,2.7,1,'Retained regression dataset\nN = 236; 24 inputs')
box(7.1,4.2,2.7,1,'Seven regressors\nETR, HGB, RF, GB\nGB Huber, ADA, XGB')
arrow((3,4.7),(3.5,4.7));arrow((6.45,4.7),(6.95,4.7))
box(.2,2.1,4.1,1.1,'Same dataset; three train–test ratios\n80/20 · 70/30 · 75/25\nFive-fold CV within TRAIN')
box(5.2,2.1,4.5,1.1,'Same N236 source dataset\n231 eligible bead labels\n236 diameter-regime labels\nGB and SVC')
arrow((4.3,4.05),(2.25,3.35));arrow((5.7,4.05),(7.45,3.35))
box(2.15,.3,5.7,1,'Recipe-based application\nDiameter and morphology assessment\nBounded candidates for experimental testing')
arrow((2.25,1.95),(3.5,1.45));arrow((7.45,1.95),(6.4,1.45))
save(fig,'Figure_1_workflow','Study workflow centered on the single retained 236-record regression dataset. Seven models use 24 common inputs and three partitions of that same dataset. Historical response-informed selection and label eligibility are documented explicitly. Candidate recipes require experimental validation.')
(RES/'figure_captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding='utf-8')
print('Figures 1–4 now present N236 only.')
