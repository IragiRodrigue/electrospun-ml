"""Publication figures: measured results and original experimental images, vector diagrams."""
from pathlib import Path
import json,shutil,zipfile
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,Ellipse,FancyArrowPatch,FancyBboxPatch,Polygon
from matplotlib.colors import LinearSegmentedColormap,Normalize
from PIL import Image

NAVY='#153142';TEAL='#176c86';COPPER='#c58242';PALE='#e8f1f3';GRAY='#65747b';LIGHT='#b4c8cf'
MODELS=['ETR','HGB','RF','GB','GB_HUBER','ADA','XGB']
LABELS=['ETR','HGB','RF','GB','GB Huber','ADA','XGB']

def build_figures(root, stop_after=None):
 root=Path(root);out=root/'02_Figures/Author_Structure';out.mkdir(exist_ok=True);res=root/'04_Results'
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':NAVY,'text.color':NAVY,'axes.edgecolor':GRAY,'xtick.color':NAVY,'ytick.color':NAVY})
 def save(fig,n):
  fig.savefig(out/f'Figure_{n}.pdf',bbox_inches='tight');fig.savefig(out/f'Figure_{n}.png',dpi=600,bbox_inches='tight');fig.savefig(root/f'_qa/Figure_{n}_publication_preview.png',dpi=120,bbox_inches='tight');plt.close(fig)
 source=root/'01_Manuscript/electrospinning_ml_manuscript_revised.docx'
 if source.exists():
  z=zipfile.ZipFile(source)
  for n,media in [(1,'image1.png'),(5,'image18.png')]: (out/f'Figure_{n}.png').write_bytes(z.read('word/media/'+media))
 else:
  for n in [1,5]:shutil.copy2(root/f'06_Data/Illustrations/Figure_{n}.png',out/f'Figure_{n}.png')
 data=pd.read_excel(root/'06_Data/dataset_236_plus44.xlsx');vd=json.loads((root/'03_Code/variable_dictionary.json').read_text(encoding='utf-8'));features=[r[0] for r in vd];abbr={r[0]:r[1] for r in vd}
 met=pd.read_csv(res/'regression_fixed_24.csv').query("dataset=='N236'");m80=met[met.split=='80/20'].set_index('model').loc[MODELS]
 # Reusable vector pictograms, with genuine SEM inset only.
 def arrow(ax,a,b,dashed=False):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,lw=1.4,color=TEAL,linestyle='--' if dashed else '-'))
 def box(ax,x,y,w,h,text,face=PALE,fs=10):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.08',facecolor=face,edgecolor=LIGHT,lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color=NAVY)
 def beaker(ax,x,y):
  ax.plot([x-.28,x-.28,x+.28,x+.28],[y+.35,y-.28,y-.28,y+.35],c=NAVY,lw=1.5);ax.add_patch(Rectangle((x-.26,y-.26),.52,.34,fc='#b8d8e1',ec='none'))
  for j in range(3):
   t=np.linspace(0,1,70);ax.plot(x-.20+.4*t,y-.18+j*.09+.025*np.sin(t*20+j),c=TEAL,lw=.8)
 def syringe(ax,x,y):
  ax.add_patch(Rectangle((x-.4,y+.08),.6,.20,fc=PALE,ec=NAVY));ax.plot([x-.58,x-.4],[y+.18,y+.18],c=NAVY,lw=1.5);ax.plot([x+.2,x+.4],[y+.18,y+.18],c=NAVY,lw=1);t=np.linspace(0,1,100);ax.plot(x+.4+.5*t,y+.18-.5*t+.06*t*np.sin(35*t),c=TEAL,lw=1);ax.add_patch(Ellipse((x+.8,y-.4),.22,.4,fc=LIGHT,ec=NAVY))
 def record(ax,x,y):
  ax.add_patch(Rectangle((x-.42,y-.32),.84,.65,fc='white',ec=NAVY,lw=1))
  for j in range(1,4):ax.plot([x-.42,x+.42],[y-.32+j*.16]*2,c=LIGHT,lw=.7)
  for a in [-.15,.13]:ax.plot([x+a]*2,[y-.32,y+.33],c=LIGHT,lw=.7)
  ax.add_patch(Rectangle((x-.42,y+.17),.84,.16,fc=TEAL,ec='none'))
 def network(ax,x,y):
  for off in [-.24,0,.24]:
   tx=x+off
   ax.plot([tx,tx],[y+.23,y+.07],c=TEAL,lw=1)
   ax.plot([tx,tx-.08],[y+.07,y-.10],c=TEAL,lw=1)
   ax.plot([tx,tx+.08],[y+.07,y-.10],c=TEAL,lw=1)
   for xx,yy in [(tx,y+.23),(tx-.08,y-.10),(tx+.08,y-.10)]:ax.add_patch(Circle((xx,yy),.027,fc=TEAL))
  ax.text(x,y-.25,'trees',ha='center',fontsize=6)
 def monitor(ax,x,y):
  ax.add_patch(FancyBboxPatch((x-.45,y-.24),.9,.55,boxstyle='round,pad=.01',fc='white',ec=NAVY,lw=1.3));ax.plot([x,x],[y-.24,y-.39],c=NAVY);ax.plot([x-.2,x+.2],[y-.39]*2,c=NAVY);ax.add_patch(Rectangle((x-.43,y+.18),.86,.11,fc=TEAL));ax.plot([x-.31,x-.13,x+.05,x+.29],[y-.1,y+.06,y-.02,y+.12],c=COPPER,lw=1.5)
 # Figure 2: experimental-to-model workflow, short scientific labels.
 fig=plt.figure(figsize=(10.6,10.4));ax=fig.add_axes([.025,.025,.95,.95]);ax.set(xlim=(0,12),ylim=(0,11));ax.axis('off')
 ax.text(.1,10.75,'A   Experimental observations',weight='bold',fontsize=13)
 xs=np.linspace(.8,11.2,6);y=9.65
 beaker(ax,xs[0],y);syringe(ax,xs[1],y)
 sem=Image.open(out/'Figure_5.png');crop=sem.crop((int(sem.width*.67),int(sem.height*.52),sem.width,sem.height));ax.imshow(crop,extent=(xs[2]-.48,xs[2]+.48,y-.35,y+.35))
 # ImageJ measurement icon, schematic fibers and diameter caliper.
 for off in [-.22,0,.22]:ax.plot([xs[3]-.4,xs[3]+.4],[y+off-.1,y+off+.1],lw=5,c=LIGHT)
 ax.annotate('',xy=(xs[3],y+.13),xytext=(xs[3]-.025,y-.07),arrowprops=dict(arrowstyle='<->',color=COPPER,lw=1.2))
 hs=np.array([1,3,6,8,5,2]);ax.bar(xs[4]-.4+np.arange(6)*.14,hs*.065,width=.11,color=TEAL,bottom=y-.08);ax.plot([xs[4]-.5,xs[4]+.5],[y-.08]*2,c=GRAY,lw=.8)
 record(ax,xs[5],y)
 labels=['Polymer solution','Electrospinning','SEM imaging','ImageJ measurement','Diameter distribution','Experimental record']
 for i,x in enumerate(xs):
  ax.text(x,8.98,labels[i],ha='center',va='top',fontsize=9)
  if i<5:arrow(ax,(x+.60,y),(xs[i+1]-.62,y))
 ax.text(xs[4],8.62,'Mean diameter',ha='center',fontsize=8,color=GRAY)
 arrow(ax,(11.2,8.65),(11.2,8.15));arrow(ax,(11.2,8.15),(6,8.15))
 ax.text(.1,7.9,'B   Physicochemical modeling and validation',weight='bold',fontsize=13)
 for x,t in [(1.7,'24 inputs'),(5.0,'Data preparation'),(8.3,'Train / test splitting')]:box(ax,x-1.32,6.85,2.64,.63,t)
 arrow(ax,(3.05,7.16),(3.65,7.16));arrow(ax,(6.35,7.16),(6.95,7.16))
 ax.text(1.7,6.58,'Formulation · process · material properties',ha='center',fontsize=7.6);ax.text(5,6.58,'Units · aliases · consistency checks',ha='center',fontsize=7.6);ax.text(8.3,6.58,'80/20 · 75/25 · 70/30',ha='center',fontsize=8)
 arrow(ax,(8.3,6.35),(8.3,6.05));box(ax,.4,4.85,4.65,1.1,'REGRESSION\nETR · HGB · RF · GB · GB Huber · ADA · XGB\nTrain-fitted pipeline · fixed settings · five-fold CV',fs=9)
 box(ax,6.35,4.85,5.15,1.1,'CLASSIFICATION\nGB · SVC\nTRAIN preprocessing · nested randomized search',fs=9)
 arrow(ax,(8.3,6.07),(2.7,6.07));arrow(ax,(2.7,6.07),(2.7,5.98));arrow(ax,(8.3,6.07),(8.3,5.98))
 # True tuning design, distinct from fixed regression.
 ax.text(.6,4.37,'Regression tuning: separate sensitivity analysis',fontsize=8,color=GRAY)
 ax.text(6.58,4.35,'60 candidate settings · inner CV (K = 3)',fontsize=9,weight='bold')
 for rr in range(3):
  ax.text(6.6,3.9-rr*.32,f'Fold {rr+1}',fontsize=8,va='center')
  for cc in range(3):ax.add_patch(Rectangle((7.35+cc*.72,3.79-rr*.32),.61,.23,fc=COPPER if rr==cc else TEAL,ec='white'))
 ax.text(9.85,3.6,'Best mean F1\n↓\nOuter fold evaluation',ha='center',va='center',fontsize=8)
 arrow(ax,(9.45,3.6),(9.65,3.6));ax.text(8.7,2.75,'5 outer folds → final TRAIN refit → TEST',ha='center',fontsize=8)
 box(ax,.4,3.25,4.65,.75,'Evaluation and model comparison\nR² · MAE · MSE · RMSE / F1 · ROC-AUC',fs=9)
 arrow(ax,(2.7,4.75),(2.7,4.08));box(ax,.4,1.94,4.65,.73,'Model interpretation\nPermutation importance · SHAP',fs=9);arrow(ax,(2.7,3.16),(2.7,2.75))
 ax.text(6.58,2.33,'TRAIN',color=TEAL,fontsize=8,weight='bold');ax.text(7.4,2.33,'VALIDATION',color=COPPER,fontsize=8,weight='bold')
 ax.text(.1,1.43,'C   Application and process design',weight='bold',fontsize=13)
 monitor(ax,3.0,.65);ax.text(4,.69,'Forward diameter prediction\nMorphology assessment\nInverse recipe design',va='center',fontsize=10);arrow(ax,(2.7,1.82),(2.7,1.22));arrow(ax,(8.6,2.57),(8.6,.7));arrow(ax,(8.6,.7),(7.25,.7));save(fig,2)
 # Figure 3: actionable recipe search and prospective feedback.
 fig=plt.figure(figsize=(10.4,6.4));ax=fig.add_axes([.03,.03,.94,.94]);ax.set(xlim=(0,12),ylim=(0,7));ax.axis('off')
 ax.text(.1,6.72,'Inverse design of electrospinning conditions',fontsize=14,weight='bold')
 for x,d in zip([.65,1.35,2.05],[200,500,1000]):
  ax.add_patch(Rectangle((x-.20,5.27),.4,.24*(d/200)**.5,fc=TEAL,alpha=.8));ax.text(x,5.02,str(d),ha='center',fontsize=8)
 ax.text(1.35,4.67,'Target diameter (nm)',ha='center',fontsize=9)
 box(ax,.15,3.35,2.45,.8,'Polymer–solvent choices\nComposition and bounds',fs=9);beaker(ax,1.35,2.65)
 box(ax,3.45,4.75,3.1,1.0,'Candidate recipe generation\nCON · VOL · DIS · FLOW\nObserved chemistry bounds',fs=10);arrow(ax,(2.65,5.55),(3.34,5.25));arrow(ax,(2.65,3.75),(3.34,5.05))
 record(ax,5,3.75);ax.text(5,3.18,'Recalculate 24 descriptors',ha='center',fontsize=9);arrow(ax,(5,4.68),(5,4.2))
 box(ax,7.4,4.75,4.35,1.05,'',fs=11);ax.text(10.0,5.28,'Forward surrogate: ETR\nPredicted diameter d̂',ha='center',va='center',fontsize=10);network(ax,8.05,5.28)
 box(ax,7.4,3.05,4.35,.82,'Morphology screen: GB\nP(beads) ≤ selected threshold',fs=10);arrow(ax,(6.0,3.7),(7.28,5.05));arrow(ax,(9.5,4.65),(9.5,3.96))
 box(ax,7.4,1.35,4.35,.95,'Rank candidate recipes\nMinimize |d̂ − dtarget|',fs=11);arrow(ax,(9.5,2.96),(9.5,2.40));arrow(ax,(7.30,1.82),(6.6,1.82))
 box(ax,3.4,1.35,3.1,.95,'Recommended conditions\nRecipe · diameter · bead score',face='#f5eee5',fs=10)
 arrow(ax,(3.32,1.82),(2.8,1.82),True);box(ax,.15,1.35,2.55,.95,'Fabrication and SEM\nProspective confirmation',face='white',fs=9)
 ax.text(6,.28,'Candidate ranking is model-based; the dashed branch requires new experiments.',ha='center',fontsize=9,color=GRAY);save(fig,3)
 if stop_after==3:return
 # Distribution and predictor correlation, actual experimental rows only.
 fig,axs=plt.subplots(1,2,figsize=(9,3.9),layout='constrained');axs[0].hist(data.diameter_nm,bins=np.arange(0,3801,200),color=TEAL,ec='white');axs[0].set(xlabel='Mean fiber diameter (nm)',ylabel='Experimental observations',title='(a) Diameter distribution');axs[1].boxplot(data.diameter_nm,orientation='horizontal',widths=.5,patch_artist=True,boxprops=dict(facecolor=PALE,edgecolor=TEAL),medianprops=dict(color=COPPER));axs[1].set(xlabel='Mean fiber diameter (nm)',yticks=[],title='(b) Median and dispersion');save(fig,4)
 corr=data[features].corr();cmap=LinearSegmentedColormap.from_list('phys',[TEAL,'#fff',COPPER]);fig,ax=plt.subplots(figsize=(9.4,8.5),layout='constrained');im=ax.imshow(corr,cmap=cmap,vmin=-1,vmax=1);ax.set(xticks=range(24),xticklabels=[abbr[f] for f in features],yticks=range(24),yticklabels=[abbr[f] for f in features]);ax.tick_params(axis='x',rotation=90,labelsize=9);ax.tick_params(axis='y',labelsize=9);fig.colorbar(im,ax=ax,fraction=.035,pad=.025,label='Pearson r').solids.set_rasterized(False);save(fig,6)
 # All-variable importance and value-colored SHAP; training/test bars across splits.
 fig=plt.figure(figsize=(12,11),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1,1.25]);axA=fig.add_subplot(gs[0,0]);axB=fig.add_subplot(gs[1,0]);axC=fig.add_subplot(gs[0,1]);axD=fig.add_subplot(gs[1,1])
 pi=pd.read_csv(res/'ETR24_permutation_importance.csv').iloc[::-1];axA.barh(pi.abbreviation,pi.importance,xerr=pi['std'],color=TEAL,error_kw=dict(ecolor=NAVY,lw=.8,capsize=1.5));axA.set(xlabel='Decrease in test R²',title='(a) Permutation importance');axA.tick_params(axis='y',labelsize=8);axA.grid(axis='x',alpha=.15);axA.set_axisbelow(True)
 sv=pd.read_csv(res/'ETR_SHAP_log_diameter_test80.csv');si=pd.read_csv(res/'ETR_SHAP_importance.csv').iloc[::-1];rng=np.random.default_rng(42);cm=LinearSegmentedColormap.from_list('value',[TEAL,'#d5dde0',COPPER])
 for j,f in enumerate(si.feature):
  vals=sv[f].to_numpy();raw=data.iloc[sv.row_id.astype(int)][f].to_numpy(dtype=float);lo,hi=np.nanmin(raw),np.nanmax(raw);colors=np.zeros(len(raw)) if hi==lo else (raw-lo)/(hi-lo);axB.scatter(vals,j+rng.uniform(-.26,.26,len(vals)),s=11,c=colors,cmap=cm,vmin=0,vmax=1,alpha=.86,edgecolors='none')
 axB.axvline(0,c=GRAY,lw=.7);axB.set(yticks=range(24),yticklabels=[abbr[f] for f in si.feature],xlabel='SHAP value in log-diameter space',title='(b) Tree SHAP');axB.tick_params(axis='y',labelsize=8)
 cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=cm),ax=axB,fraction=.03,pad=.015,shrink=.6,ticks=[0,1]);cb.set_ticklabels(['Low','High']);cb.set_label('Predictor value',fontsize=8);cb.solids.set_rasterized(False)
 for ax,key,title,legendprefix in [(axC,'Train_R2','(c) Training performance','Train'),(axD,'Test_R2','(d) Test performance','Test')]:
  for j,(split,label,col) in enumerate([('70/30','70%' if key=='Train_R2' else '30%',NAVY),('75/25','75%' if key=='Train_R2' else '25%',TEAL),('80/20','80%' if key=='Train_R2' else '20%',COPPER)]):
   vals=met[met.split==split].set_index('model').loc[MODELS,key];ax.bar(np.arange(7)+(j-1)*.24,vals,width=.23,color=col,label=f'{legendprefix} {label}')
  ax.set(xticks=range(7),xticklabels=LABELS,ylabel='Coefficient of determination (R²)',title=title,ylim=(0,1.12));ax.tick_params(axis='x',rotation=45,labelsize=8);ax.legend(fontsize=8,frameon=False,loc='upper right');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 save(fig,7)
 # Parity panels in two columns for label readability at manuscript width.
 pred=pd.read_csv(res/'regression_predictions_24.csv').query("dataset=='N236' and split=='80/20'");fig,axs=plt.subplots(4,2,figsize=(9,10),layout='constrained')
 from sklearn.metrics import r2_score
 for i,ax in enumerate(axs.flat):
  model=MODELS[i] if i<7 else 'ETR';d=pred[pred.model==model]
  roles=[('Train',TEAL),('Test',COPPER)] if i<7 else [('CV',NAVY)]
  for role,c in roles:
   t=d[d.role==role];ax.scatter(t.actual_nm,t.prediction_nm,s=16,alpha=.7,color=c,label=role,edgecolors='white',lw=.25)
  ax.plot([0,3800],[0,3800],'--',c=GRAY,lw=.8);ax.set(xlim=(0,3800),ylim=(0,3800),xlabel='Measured diameter (nm)',ylabel='Predicted diameter (nm)',title=f'({chr(97+i)}) '+model.replace('_',' ')+(' · OOF' if i==7 else ''));ax.legend(fontsize=8,frameon=False,loc='upper left');ax.tick_params(labelsize=8);ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
 save(fig,8)
 # Error plot: same parallel train/test visual grammar as the user's example.
 fig,axs=plt.subplots(3,1,figsize=(7.8,9.0),layout='constrained')
 for i,(ax,key,unit) in enumerate(zip(axs,['MAE','MSE','RMSE'],['MAE (nm)','MSE (nm²)','RMSE (nm)'])):
  for j,(role,col) in enumerate([('Train',TEAL),('Test',COPPER)]):
   vals=m80[f'{role}_RMSE'].to_numpy()**2 if key=='MSE' else m80[f'{role}_{key}'].to_numpy();ax.bar(np.arange(7)+(j-.5)*.34,vals,width=.33,color=col,label=role)
  ax.set(xticks=range(7),xticklabels=LABELS,ylabel=unit);ax.text(.015,.93,f'({chr(97+i)})',transform=ax.transAxes,va='top',weight='bold');ax.legend(loc='upper right',frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 save(fig,9)
 cand=pd.read_csv(res/'inverse_candidate_conditions.csv').query('rank==1');fig,ax=plt.subplots(figsize=(8.5,4.8),layout='constrained');x=np.arange(3);ax.bar(x-.16,cand.target_nm,width=.30,color=LIGHT,label='Requested diameter');ax.bar(x+.16,cand.prediction_nm,width=.30,color=TEAL,label='ETR prediction')
 for j,(_,r) in enumerate(cand.iterrows()):ax.text(j,r.prediction_nm+28,f'{r.prediction_nm:.1f} nm\nGB P(beads)={r.bead_probability:.3f}',ha='center',fontsize=9)
 ax.set(xticks=x,xticklabels=['200 nm','500 nm','1,000 nm'],xlabel='Inverse-design target',ylabel='Diameter (nm)',ylim=(0,1250));ax.legend(loc='upper left',frameon=False);save(fig,10)
 shutil.copy2(root/'02_Figures/Figure_7_application.png',out/'Figure_11.png')
 # Transparent supporting visuals: CV remains visible, not replaced by training fit.
 fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
 for j,(split,col) in enumerate([('70/30',NAVY),('75/25',TEAL),('80/20',COPPER)]):
  vals=met[met.split==split].set_index('model').loc[MODELS,'CV_R2'];ax.bar(np.arange(7)+(j-1)*.24,vals,width=.23,color=col,label=f'{split} split')
 ax.set(xticks=range(7),xticklabels=LABELS,ylabel='Pooled five-fold OOF R²',ylim=(0,.85));ax.legend(frameon=False,ncol=3);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.savefig(root/'02_Figures/Figure_S4_CV_comparison.pdf',bbox_inches='tight');fig.savefig(root/'02_Figures/Figure_S4_CV_comparison.png',dpi=600,bbox_inches='tight');plt.close(fig)
 print('Publication figures updated: 2–4, 6–10 and S4; original setup and SEM retained.')

if __name__=='__main__':build_figures(Path(__file__).resolve().parents[1])
