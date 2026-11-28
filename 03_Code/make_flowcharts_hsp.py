"""Flowcharts with explicit data paths and a calculated Hansen descriptor figure."""
from pathlib import Path
import json,shutil
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Ellipse,Polygon,FancyArrowPatch,FancyBboxPatch
from chemistry import solvent_props,pol_props
INK='#153142';TEAL='#176c86';AMBER='#c58242';PALE='#edf4f6';LINE='#94b3bf'

def draw(root):
 root=Path(root);out=root/'02_Figures/Publication_Final';out.mkdir(exist_ok=True)
 old=root/'02_Figures/Author_Structure'
 if not (old/'Figure_4.png').exists():
  from make_publication_figures import build_figures
  build_figures(root)
 for i in [1]+list(range(4,12)):
  target=i if i==1 else i+1
  for ext in ['png','pdf']:
   if (old/f'Figure_{i}.{ext}').exists():shutil.copy2(old/f'Figure_{i}.{ext}',out/f'Figure_{target}.{ext}')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'text.color':INK,'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False})
 def save(fig,n):
  fig.savefig(out/f'Figure_{n}.pdf',bbox_inches='tight',pad_inches=.13);fig.savefig(out/f'Figure_{n}.png',dpi=600,bbox_inches='tight',pad_inches=.13);fig.savefig(root/f'_qa/workflow_v3_{n}.png',dpi=120,bbox_inches='tight');plt.close(fig)
 def chart(size,lim):
  f,a=plt.subplots(figsize=size);a.set(xlim=(0,lim[0]),ylim=(0,lim[1]));a.axis('off');f.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01);return f,a
 def path(ax,pts,label=None,at=None,dash=False):
  for j,(a,b) in enumerate(zip(pts,pts[1:])):
   if j==len(pts)-2:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.4,color=TEAL,linestyle='--' if dash else '-'))
   else:ax.plot([a[0],b[0]],[a[1],b[1]],c=TEAL,lw=1.4,ls='--' if dash else '-')
  if label:ax.text(*at,label,fontsize=9,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=1))
 def process(ax,x,y,w,h,text,kind='process',color=PALE,fs=11):
  if kind=='terminal':shape=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0.0,rounding_size={h/2}',fc=color,ec=TEAL,lw=1.2)
  elif kind=='decision':shape=Polygon([(x-w/2,y),(x,y+h/2),(x+w/2,y),(x,y-h/2)],fc='#faf3e9',ec=AMBER,lw=1.3)
  elif kind=='input':shape=Polygon([(x-w/2+.18,y-h/2),(x+w/2,y-h/2),(x+w/2-.18,y+h/2),(x-w/2,y+h/2)],fc=color,ec=TEAL,lw=1.1)
  else:shape=Rectangle((x-w/2,y-h/2),w,h,fc=color,ec=TEAL,lw=1.1)
  ax.add_patch(shape);ax.text(x,y,text,ha='center',va='center',fontsize=fs,linespacing=1.35,color='white' if color in [INK,TEAL] else INK)
 # Main flowchart: common experiment/data path, explicit TRAIN and locked TEST branches.
 fig,ax=chart((9.3,10.7),(10,12))
 ax.text(.15,11.75,'EXPERIMENT → DATA → MODEL → PROCESS DESIGN',fontsize=12,weight='bold',color=TEAL)
 for x,lab in zip([1.3,3.8,6.3,8.8],['Polymer solution','Electrospinning','SEM imaging','ImageJ analysis']):process(ax,x,10.95,2.15,.58,lab,color='white',fs=10)
 for a,b in [(2.38,2.7),(4.88,5.2),(7.38,7.7)]:path(ax,[(a,10.95),(b,10.95)])
 process(ax,5,9.68,5.4,.72,'Diameter distribution → mean diameter\nFormulation + process + morphology record',kind='input',fs=11)
 path(ax,[(8.8,10.65),(8.8,9.68),(7.72,9.68)])
 process(ax,5,8.38,5.4,.72,'Data curation and descriptor calculation\n24 physicochemical inputs',fs=11);path(ax,[(5,9.3),(5,8.77)])
 process(ax,5,7.15,5.4,.65,'Train–test partitioning\n80/20 · 75/25 · 70/30',color=TEAL,fs=11);path(ax,[(5,7.99),(5,7.51)])
 process(ax,3.3,5.98,4.25,.62,'TRAIN: fit preprocessing',fs=11);process(ax,8.15,5.98,2.8,.62,'TEST: hold aside',color='white',fs=10.5)
 path(ax,[(5,6.8),(5,6.54),(3.3,6.54),(3.3,6.32)]);path(ax,[(5,6.54),(8.15,6.54),(8.15,6.32)])
 process(ax,1.75,4.65,3.1,1.04,'REGRESSION\nSeven tree ensembles\nFixed settings · 5-fold CV',fs=10)
 process(ax,5.5,4.65,3.35,1.04,'CLASSIFICATION\nGB · SVC\n60 settings · nested CV',fs=10)
 path(ax,[(3.3,5.64),(3.3,5.4),(1.75,5.4),(1.75,5.2)]);path(ax,[(3.3,5.4),(5.5,5.4),(5.5,5.2)])
 process(ax,3.6,3.07,6.15,.73,'Model comparison and test evaluation\nR² · MAE · RMSE / F1 · ROC-AUC',fs=11)
 path(ax,[(1.75,4.1),(1.75,3.71),(3.6,3.71),(3.6,3.47)]);path(ax,[(5.5,4.1),(5.5,3.71),(3.6,3.71)])
 path(ax,[(8.15,5.64),(8.15,3.07),(6.72,3.07)],label='Final evaluation',at=(8.15,4.0))
 process(ax,3.6,1.87,6.15,.65,'Selected models and interpretation\nETR · GB / SVC · permutation importance · SHAP',fs=10.5);path(ax,[(3.6,2.67),(3.6,2.24)])
 process(ax,3.6,.65,6.15,.65,'Web application\nForward prediction + inverse design',kind='terminal',color=TEAL,fs=11);path(ax,[(3.6,1.51),(3.6,1.02)])
 ax.text(8.15,1.15,'Tuning protocol:\n3 inner folds\n5 outer folds',ha='center',fontsize=10,color=TEAL)
 save(fig,2)
 # Inverse-design flowchart: decision, no-feasible-candidate branch, ranked feasible set.
 fig,ax=chart((8.6,9.3),(10,11))
 process(ax,4.4,10.4,6.3,.65,'Target diameter + formulation constraints',kind='terminal',color=INK,fs=12)
 process(ax,4.4,9.12,6.3,.77,'Generate candidate preparation conditions\nObserved recipes · CON, VOL, DIS, FLOW bounds',fs=11)
 path(ax,[(4.4,10.05),(4.4,9.54)])
 process(ax,4.4,7.8,6.3,.68,'Calculate the 24 physicochemical descriptors',fs=11);path(ax,[(4.4,8.71),(4.4,8.18)])
 process(ax,4.4,6.48,6.3,.78,'Predict diameter with ETR\nEstimate bead score with GB',fs=11);path(ax,[(4.4,7.42),(4.4,6.9)])
 process(ax,4.4,4.92,5.0,1.35,'Any recipes meet\nthe bead-score threshold?',kind='decision',fs=11);path(ax,[(4.4,6.06),(4.4,5.62)])
 process(ax,8.9,4.92,1.9,.8,'No feasible\ncandidate',kind='terminal',color='white',fs=10)
 path(ax,[(6.94,4.92),(7.92,4.92)],label='No',at=(7.4,5.17))
 process(ax,4.4,3.22,6.3,.78,'Rank feasible recipes by target deviation\nJ = |predicted diameter − target diameter|',fs=11)
 path(ax,[(4.4,4.22),(4.4,3.65)],label='Yes',at=(4.78,3.96))
 process(ax,4.4,1.82,6.3,.77,'Return ranked recipes\nComposition · process settings · predicted outputs',kind='terminal',color=TEAL,fs=11);path(ax,[(4.4,2.8),(4.4,2.24)])
 process(ax,4.4,.42,6.3,.63,'Fabrication → SEM–ImageJ confirmation',color='white',fs=11);path(ax,[(4.4,1.4),(4.4,.77)],dash=True)
 ax.text(8.85,1.75,'Dashed path:\nprospective\nexperiments',ha='center',fontsize=9,color=TEAL)
 save(fig,4)
 # HSP construction from an observed PCL / CHF / DMF recipe.
 df=pd.read_excel(root/'06_Data/dataset_236_plus44.xlsx')
 rows=df[(df.polymer_1_name=='PCL')&(df.solvent_1_name=='CHF')&(df.solvent_2_name=='DMF')&(np.isclose(df.polymer_1_share,1))];row=rows.iloc[0];phi=float(row.solvent_2_ratio)
 dims=['hsp_d','hsp_p','hsp_h'];s1=np.array([solvent_props['CHF'][k] for k in dims]);s2=np.array([solvent_props['DMF'][k] for k in dims]);p=np.array([pol_props['PCL'][k] for k in dims]);mix=(1-phi)*s1+phi*s2;weighted=np.array([2,1,1]);ra=float(np.linalg.norm((mix-p)*weighted))
 fig=plt.figure(figsize=(10.7,5.0),layout='constrained');gs=fig.add_gridspec(1,2,width_ratios=[1,1.15]);a=fig.add_subplot(gs[0]);x=np.arange(3)
 for j,(val,label,col) in enumerate([(s1,'Chloroform',INK),(s2,'DMF',AMBER),(mix,'Solvent mixture',TEAL)]):a.bar(x+(j-1)*.23,val,width=.22,label=label,color=col)
 a.scatter(x,p,s=45,marker='D',facecolor='white',edgecolor=INK,zorder=5,label='PCL reference');a.set(xticks=x,xticklabels=[r'$\delta_D$',r'$\delta_P$',r'$\delta_H$'],ylabel=r'Hansen parameter (MPa$^{1/2}$)',title='(a) Composition-weighted descriptors',ylim=(0,21));a.legend(fontsize=8.5,frameon=False,ncol=2,loc='upper right');a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
 a.text(.02,.02,f'Observed recipe: PCL in chloroform/DMF\nDMF volume fraction = {phi:.3f}',transform=a.transAxes,fontsize=9,va='bottom',bbox=dict(fc='white',ec='none',alpha=.9))
 b=fig.add_subplot(gs[1],projection='3d');line=np.array([(1-t)*s1+t*s2 for t in np.linspace(0,1,50)])*weighted;mw=mix*weighted;pw=p*weighted;b.plot(*line.T,c=TEAL,lw=2)
 for val,lab,col in [(s1,'CHF',INK),(s2,'DMF',AMBER)]:v=val*weighted;b.scatter(*v,s=40,c=col);b.text(*v,' '+lab,fontsize=9)
 b.scatter(*mw,s=65,c=TEAL,marker='D');b.text(*mw,' Mixture',fontsize=9);b.scatter(*pw,s=95,c=INK,marker='*');b.text(*pw,' PCL',fontsize=9);b.plot(*np.array([pw,mw]).T,c=AMBER,lw=2,ls='--')
 b.set(xlabel=r'$2\delta_D$',ylabel=r'$\delta_P$',zlabel='' ,title='(b) Polymer–solvent distance');b.text2D(.97,.68,r'$\delta_H$',transform=b.transAxes,rotation=90,fontsize=11);b.view_init(elev=22,azim=-55);b.tick_params(labelsize=8);b.xaxis.labelpad=5;b.yaxis.labelpad=5;b.zaxis.labelpad=2
 b.text2D(.06,.03,rf'$R_a$ (HRA) = {ra:.2f} MPa$^{{1/2}}$',transform=b.transAxes,fontsize=11,color=AMBER)
 save(fig,3)
 (root/'04_Results/HSP_figure_example.json').write_text(json.dumps({'source_row_in_modeling_file':int(row.name),'solvent_2_volume_fraction':phi,'polymer_hsp':p.tolist(),'solvent_1_hsp':s1.tolist(),'solvent_2_hsp':s2.tolist(),'mixture_hsp':mix.tolist(),'Ra_MPa_half':ra,'radius_R0':'not measured; no solubility sphere fitted'},indent=2),encoding='utf-8')
 print('Final flowcharts and calculated HSP graphic exported.')
if __name__=='__main__':draw(Path(__file__).resolve().parents[1])
