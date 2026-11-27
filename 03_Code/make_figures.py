"""Publication figures from the verified revision, PDF vectors and 600 dpi PNG."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
from core import ROOT,FEATURES,MODELS
from application_model import ApplicationModels

FIG=ROOT/'02_Figures';RES=ROOT/'04_Results'
FIG.mkdir(exist_ok=True)
(ROOT/'_qa').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
COLORS=['#276B8E','#D68942','#528A6D']
dictionary=json.loads((Path(__file__).parent/'variable_dictionary.json').read_text(encoding='utf-8'))
ABBR={r[0]:r[1] for r in dictionary}
metrics=pd.read_csv(RES/'regression_fixed_24.csv')
pred=pd.read_csv(RES/'regression_predictions_24.csv')
clf=pd.read_csv(RES/'classification_nested_24.csv')
captions={}

def save(fig,name,caption):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(FIG/(name+'.png'),dpi=600,bbox_inches='tight')
    # Compact QA image is not a submission figure.
    fig.savefig(ROOT/'_qa'/(name+'_preview.png'),dpi=110,bbox_inches='tight')
    plt.close(fig);captions[name]=caption

import runpy
runpy.run_path(str(Path(__file__).parent/'make_single_cohort_figures.py'),run_name='__main__')
captions=json.loads((RES/'figure_captions.json').read_text(encoding='utf-8'))
datasets={'N236':pd.read_excel(ROOT/'06_Data/dataset_236_plus44.xlsx')}
runtime=ApplicationModels();data=datasets['N236'];test_ids=pred[(pred.dataset=='N236')&(pred.model=='ETR')&(pred['split']=='80/20')&(pred.role=='Test')].row_id.to_numpy(dtype=int)
def original_scale_r2(model,X,y):return r2_score(y,np.clip(model.predict(X),0,None))
importance=permutation_importance(runtime.models['ETR'],data.iloc[test_ids][FEATURES],data.iloc[test_ids].diameter_nm,scoring=original_scale_r2,n_repeats=5,random_state=42,n_jobs=1)
imp=pd.DataFrame(dict(feature=FEATURES,abbreviation=[ABBR[f] for f in FEATURES],importance=importance.importances_mean,std=importance.importances_std)).sort_values('importance',ascending=False)
imp.to_csv(RES/'ETR24_permutation_importance.csv',index=False)
fig,ax=plt.subplots(figsize=(7.5,5),layout='constrained');d=imp.head(12).sort_values('importance')
ax.barh(d.abbreviation,d.importance,xerr=d['std'],capsize=2,color=COLORS[0]);ax.axvline(0,color='#6c7980',linewidth=.7);ax.set(xlabel='Decrease in test R² after permutation',ylabel='Input abbreviation');ax.grid(axis='x',alpha=.15)
save(fig,'Figure_5_importance','Top 12 ETR permutation importances for the N236 80/20 test partition. Bars are mean R² decreases across five permutations; error bars are their standard deviations, not confidence intervals. Abbreviations are defined in Table S1. Correlated and derived descriptors share information; importances do not establish causal mechanisms or effect directions.')

fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for row,(target,label) in enumerate([('bead_flag','Bead presence'),('thick_flag','Diameter ≥ 1,000 nm')]):
    for col,(cv,test,metric) in enumerate([('CV_OOF_F1','Test_F1','F1'),('CV_OOF_ROC_AUC','Test_ROC_AUC','ROC-AUC')]):
        ax=axes[row,col];positions=np.arange(3);width=.19
        for k,(model,color) in enumerate([('GB',COLORS[0]),('SVC',COLORS[1])]):
            d=clf[(clf.target==target)&(clf.model==model)].set_index('test_size').loc[[.2,.3,.25]]
            ax.bar(positions+(k*2-1.5)*width,d[cv],width,label=f'{model} nested OOF',color=color,alpha=.48)
            ax.bar(positions+(k*2-.5)*width,d[test],width,label=f'{model} test',color=color)
        ax.set_xticks(positions,['80/20','70/30','75/25']);ax.set(ylim=(0,1.05),ylabel=metric,title=label);ax.grid(axis='y',alpha=.15)
        if row==0 and col==0:ax.legend(fontsize=8,frameon=False,ncol=2)
save(fig,'Figure_6_classification','GB and SVC classification using the common 24-input space. F1 and ROC-AUC are shown for nested out-of-fold evaluation and the test partitions. Both tasks use the same N236 source dataset: bead classification excludes five unknown labels, leaving 231 eligible observations; the diameter-regime task uses all 236 observations. The classifier protocol differs from the fixed-parameter regression benchmark.')

candidate_rows=[]
for target in [200,500,1000]:
    result=runtime.inverse(target,.2)
    for rank,row in enumerate(result['candidates'],1):
        candidate_rows.append(dict(target_nm=target,rank=rank,prediction_nm=row['prediction_nm'],target_deviation_nm=row['target_deviation_nm'],bead_probability=row['bead_probability'],source_row=row['source_row'],variant=row['variant'],**row['recipe']))
candidate=pd.DataFrame(candidate_rows);candidate.to_csv(RES/'inverse_candidate_conditions.csv',index=False)
best=candidate[candidate['rank']==1]
fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained');x=np.arange(len(best))
ax.bar(x-.18,best.target_nm,.36,label='Requested target',color='#b9cbd3');ax.bar(x+.18,best.prediction_nm,.36,label='ETR prediction',color=COLORS[0]);ax.set_xticks(x,[f'{t:g} nm' for t in best.target_nm]);ax.set(ylabel='Diameter (nm)',xlabel='Candidate-generation target');ax.legend(frameon=False);ax.grid(axis='y',alpha=.15)
for xx,(_,r) in zip(x,best.iterrows()):ax.text(xx,r.prediction_nm+35,f'GB P(bead)={r.bead_probability:.3f}',ha='center',fontsize=8)
save(fig,'Figure_8_candidates','Illustrative bounded candidate conditions generated by ETR and screened with GB bead probability ≤0.20. Agreement with the requested target measures surrogate self-consistency, not accuracy on fabricated fibers. All candidates require prospective experimental testing.')

fig,ax=plt.subplots(figsize=(10,9),layout='constrained')
corr=data[FEATURES].corr().to_numpy();im=ax.pcolormesh(corr,cmap='RdBu_r',vmin=-1,vmax=1,edgecolors='white',linewidth=.2)
ax.set_xticks(np.arange(24)+.5,[ABBR[f] for f in FEATURES],rotation=90,fontsize=8);ax.set_yticks(np.arange(24)+.5,[ABBR[f] for f in FEATURES],fontsize=8);ax.invert_yaxis();colorbar=fig.colorbar(im,ax=ax,label='Pearson r',fraction=.04);colorbar.solids.set_rasterized(False)
save(fig,'Figure_S2_correlations','Pearson correlations of the 24 retained inputs in N236. This descriptive matrix documents redundancy and was not used as an independent validation of feature selection.')

error_rows=[]
for ds in ['N236']:
    d=pred[(pred.dataset==ds)&(pred.model=='ETR')&(pred['split']=='80/20')&(pred.role=='Test')].copy()
    total=((d.actual_nm-d.prediction_nm)**2).sum()
    for label,mask in [('<500 nm',d.actual_nm<500),('500–<1000 nm',(d.actual_nm>=500)&(d.actual_nm<1000)),('≥1000 nm',d.actual_nm>=1000)]:
        sub=d[mask]
        error_rows.append(dict(dataset=ds,regime=label,N=len(sub),MAE=mean_absolute_error(sub.actual_nm,sub.prediction_nm),RMSE=root_mean_squared_error(sub.actual_nm,sub.prediction_nm),R2=r2_score(sub.actual_nm,sub.prediction_nm) if len(sub)>1 else np.nan,SSE_fraction=((sub.actual_nm-sub.prediction_nm)**2).sum()/total))
pd.DataFrame(error_rows).to_csv(RES/'ETR_error_subgroups.csv',index=False)

original=ROOT.parent/'02_Figures/Figure_5.png'
if original.exists():shutil.copy2(original,FIG/'Figure_S1_laboratory_morphologies.png')
else:assert (FIG/'Figure_S1_laboratory_morphologies.png').exists(),'Original laboratory panel must be supplied separately'
captions['Figure_7_application']='ElectroSpinML application. The interface accepts recipe-level composition and process conditions, calculates the retained 24 descriptors, and reports diameter and morphology assessments with their evaluation scope. Candidate generation and model comparison are separate modules. The displayed interface is a functioning local application, not an independent experimental validation.'
captions['Figure_S1_laboratory_morphologies']='Original laboratory collection photographs and SEM illustrations retained from the source package. Panels (a,b) show collected mats; (c) shows a failed gelatin morphology; (d–f) show continuous gelatin, PCL/gelatin and PCL fibers. Original calibrated 20 µm bars in (c–f) are preserved. These images illustrate laboratory morphologies and are not prospective validation of the generated candidate conditions.'
(RES/'figure_captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2),encoding='utf-8')
print('Scientific figures and supporting tables generated.',flush=True)
runpy.run_path(str(Path(__file__).parent/'classification_precision_recall.py'),run_name='__main__')
