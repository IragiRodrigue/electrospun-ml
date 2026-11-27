"""Recherche aleatoire imbriquee, 24 entrees, CPU + XGBoost CUDA optionnel."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

# Evite une seconde parallelisation BLAS a l'interieur de chaque essai.
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from sklearn.model_selection import RandomizedSearchCV
from models import REG_MODELS, CLF_MODELS, build_model, choose_device
from protocol import (load_data,holdout_indices,cv_indices,search_scorer,
    predict_values,metrics,save_splits,write_json,json_default)

HERE=Path(__file__).resolve().parent


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['all','regression','classification'],default='all')
    p.add_argument('--data-dir',type=Path,default=HERE.parents[1]/'06_Data')
    p.add_argument('--output',type=Path)
    p.add_argument('--reg-datasets',default='N236,N252',help='N236,N252 ou FULL pour le fichier complet si fourni')
    p.add_argument('--reg-file',type=Path,help='Fichier de regression personnalise, remplace --reg-datasets')
    p.add_argument('--clf-file',type=Path,help='Par defaut : dataset_258_coherent.xlsx dans --data-dir')
    p.add_argument('--reg-models',default=','.join(REG_MODELS))
    p.add_argument('--clf-models',default='GB,SVC',help='Retenus : GB,SVC ; options RF,ETR,HGB,ADA,XGB,LR')
    p.add_argument('--clf-targets',default='bead_flag,thick_flag')
    p.add_argument('--test-sizes',default='0.20',help='0.20 ou 0.20,0.30,0.25')
    p.add_argument('--trials',type=int,default=60)
    p.add_argument('--outer-folds',type=int,default=5)
    p.add_argument('--inner-folds',type=int,default=3)
    p.add_argument('--outer-repeats',type=int,default=1)
    p.add_argument('--regression-score',choices=['r2','neg_mean_absolute_error'],default='r2')
    p.add_argument('--classification-score',choices=['f1','roc_auc','balanced_accuracy'],default='f1')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--jobs',type=int,default=-1,help='Parallelisme de la recherche CPU ; XGB CUDA reste sequentiel')
    p.add_argument('--group-column',help='Identifiant de publication/experience pour separer les groupes a tous les niveaux')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke-test',action='store_true',help='Verification rapide seulement : CPU, 1 essai, 2x2 plis, petits arbres')
    p.add_argument('--check-device',action='store_true',help='Teste XGBoost CUDA puis quitte')
    a=p.parse_args()
    if a.smoke_test:
        a.trials=1;a.outer_folds=2;a.inner_folds=2;a.outer_repeats=1;a.device='cpu';a.jobs=1
    if min(a.trials,a.outer_repeats)<1 or min(a.outer_folds,a.inner_folds)<2:
        p.error('Essais/repetitions >=1 et nombres de plis >=2 requis')
    if a.jobs==0:
        p.error('--jobs ne peut pas valoir 0')
    return a


def names(text,allowed,classification=False):
    result=[]
    for name in text.split(','):
        name=name.strip().upper().replace(' ','_')
        if name=='SVM':
            name='SVC' if classification else 'SVR'
        if name not in allowed:
            raise ValueError(f'Modele inconnu : {name}. Choix : {allowed}')
        if name not in result:
            result.append(name)
    if not result:
        raise ValueError('Liste de modeles vide')
    return result


def trial_search(model_name,classification,device,args,X,y,groups,seed,folder,source_ids):
    folder.mkdir(parents=True,exist_ok=True)
    splits=cv_indices(X,y,classification,args.inner_folds,seed,groups)
    save_splits(folder/'inner_splits.csv',splits,source_ids)
    model,space=build_model(model_name,classification,device,seed,args.smoke_test)
    objective=args.classification_score if classification else args.regression_score
    search=RandomizedSearchCV(model,space,n_iter=args.trials,
        scoring=search_scorer(classification,objective),cv=splits,refit=True,
        random_state=seed,n_jobs=1 if model_name=='XGB' and device=='cuda' else args.jobs,
        pre_dispatch='n_jobs',error_score='raise',return_train_score=False)
    search.fit(X,y)
    if not np.isfinite(search.best_score_):
        raise ValueError('La recherche ne fournit aucun score fini')
    pd.DataFrame(search.cv_results_).to_csv(folder/'trials.csv',index=False,encoding='utf-8-sig')
    write_json(folder/'best_parameters.json',dict(parameters=search.best_params_,
        inner_selection_score=search.best_score_,objective=objective))
    return search


def evaluate_case(path,label,target,model_name,test_size,features,device,args,out):
    classification=target!='diameter_nm'
    folder=out/label/target/f'train{round((1-test_size)*100)}_test{round(test_size*100)}'/model_name
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():
        print(f'REPRISE : deja termine {label} {target} {test_size} {model_name}',flush=True)
        return json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    started=time.perf_counter()
    X,y,source_ids,groups,report=load_data(path,target,features,args.group_column)
    write_json(folder/'data_report.json',report)
    tr,te=holdout_indices(X,y,classification,test_size,args.seed,groups)
    pd.DataFrame([dict(row_id=int(source_ids[i]),excel_row=int(source_ids[i])+2,split=role)
        for role,indices in [('TRAIN',tr),('TEST',te)] for i in indices]).to_csv(folder/'holdout_split.csv',index=False)
    Xtr=X.iloc[tr].reset_index(drop=True);ytr=y[tr]
    gtr=None if groups is None else groups[tr]
    ids=source_ids[tr]
    fold_records=[];repeat_records=[];oof_rows=[]
    for repeat in range(args.outer_repeats):
        seed=args.seed+repeat*1000
        outer=cv_indices(Xtr,ytr,classification,args.outer_folds,seed,gtr)
        save_splits(folder/f'outer_splits_repeat{repeat+1}.csv',outer,ids)
        oof=np.full(len(tr),np.nan);oof_score=np.full(len(tr),np.nan) if classification else None
        seen=np.zeros(len(tr),dtype=int)
        for fold,(fit_idx,val_idx) in enumerate(outer,1):
            print(f'{label} {target} split={test_size:.2f} {model_name} repetition={repeat+1} pli={fold}/{len(outer)}',flush=True)
            assert not set(ids[fit_idx])&set(source_ids[te])
            assert not set(ids[val_idx])&set(source_ids[te])
            search=trial_search(model_name,classification,device,args,
                Xtr.iloc[fit_idx].reset_index(drop=True),ytr[fit_idx],
                None if gtr is None else gtr[fit_idx],seed,
                folder/f'repeat{repeat+1}_outer{fold}',ids[fit_idx])
            pred,score=predict_values(search.best_estimator_,Xtr.iloc[val_idx],classification)
            oof[val_idx]=pred;seen[val_idx]+=1
            if classification:
                oof_score[val_idx]=score
            record=dict(repeat=repeat+1,outer_fold=fold,n_fit=len(fit_idx),n_validation=len(val_idx),
                        **metrics(ytr[val_idx],pred,classification,score))
            fold_records.append(record)
            # Checkpoint des plis termines : la reprise recalcule seulement le modele incomplet.
            pd.DataFrame(fold_records).to_csv(folder/'outer_fold_metrics.csv',index=False)
        assert (seen==1).all() and np.isfinite(oof).all()
        repeat_records.append(dict(repeat=repeat+1,**metrics(ytr,oof,classification,oof_score)))
        for i in range(len(tr)):
            row=dict(repeat=repeat+1,row_id=int(ids[i]),actual=float(ytr[i]),prediction=float(oof[i]))
            if classification:
                row['decision_score']=float(oof_score[i])
            oof_rows.append(row)
    pd.DataFrame(oof_rows).to_csv(folder/'nested_oof_predictions.csv',index=False)
    pd.DataFrame(repeat_records).to_csv(folder/'nested_oof_metrics.csv',index=False)
    print(f'{label} {target} {model_name} : recherche finale sur TRAIN uniquement',flush=True)
    final=trial_search(model_name,classification,device,args,Xtr,ytr,gtr,args.seed,
                       folder/'final_search',ids)
    # TEST est consulte seulement apres la selection finale des hyperparametres.
    pred,score=predict_values(final.best_estimator_,X.iloc[te],classification)
    test_metrics=metrics(y[te],pred,classification,score)
    test_frame=pd.DataFrame(dict(row_id=source_ids[te],actual=y[te],prediction=pred))
    if classification:
        test_frame['decision_score']=score
    test_frame.to_csv(folder/'test_predictions.csv',index=False)
    joblib.dump(dict(pipeline=final.best_estimator_,features=features,target=target,
                     label_source=report['label_source'],model=model_name),folder/'best_model.joblib')
    if model_name=='XGB':
        fitted=final.best_estimator_.named_steps['model']
        if not classification:
            fitted=fitted.regressor_
        fitted.save_model(folder/'xgboost_native.json')
    summary=dict(dataset=label,target=target,model=model_name,n_features=24,N=report['N_used'],
                 N_excluded=report['N_excluded'],N_train=len(tr),N_test=len(te),test_size=test_size,
                 group_column=args.group_column,smoke_test=args.smoke_test,
                 device=device if model_name=='XGB' else 'cpu',
                 inner_selection_score=float(final.best_score_),
                 search_objective=args.classification_score if classification else args.regression_score,
                 trials_per_search=args.trials,outer_folds=args.outer_folds,
                 outer_repeats=args.outer_repeats,inner_folds=args.inner_folds)
    for key in repeat_records[0]:
        if key=='repeat' or key in ('TN','FP','FN','TP'):
            continue
        repeat_vals=np.array([r[key] for r in repeat_records])
        fold_vals=np.array([r[key] for r in fold_records])
        summary[f'CV_OOF_{key}']=float(repeat_vals.mean())
        summary[f'CV_OOF_{key}_repeat_std']=float(repeat_vals.std(ddof=1)) if len(repeat_vals)>1 else 0.
        summary[f'CV_fold_{key}_mean']=float(fold_vals.mean())
        summary[f'CV_fold_{key}_std']=float(fold_vals.std(ddof=1))
    summary.update({f'Test_{k}':v for k,v in test_metrics.items()})
    summary['elapsed_seconds']=time.perf_counter()-started
    write_json(folder/'summary.json',summary)  # Marqueur de fin ecrit en dernier.
    print('TERMINE '+json.dumps(summary,default=json_default),flush=True)
    return summary


def main():
    args=arguments()
    device,message=choose_device(args.device)
    print(message,flush=True)
    if args.check_device:
        return
    features=json.loads((HERE/'features_24.json').read_text(encoding='utf-8'))
    reg_models=names(args.reg_models,REG_MODELS)
    clf_models=names(args.clf_models,CLF_MODELS,True)
    sizes=[float(x) for x in args.test_sizes.split(',')]
    if len(set(sizes))!=len(sizes) or any(not 0<s<1 for s in sizes):
        raise ValueError('Proportions test distinctes entre 0 et 1 requises')
    targets=[t.strip() for t in args.clf_targets.split(',')]
    if not set(targets)<= {'bead_flag','thick_flag'}:
        raise ValueError('Cibles de classification : bead_flag,thick_flag')
    cases=[]
    if args.task in ('all','regression'):
        files={'N236':'dataset_236_plus44.xlsx','N252':'dataset_252_plus60.xlsx',
               'FULL':'dataset_full_343_physicochemical.xlsx'}
        if args.reg_file:
            inputs=[(args.reg_file,'CUSTOM_REG')]
        else:
            labels=[x.strip().upper() for x in args.reg_datasets.split(',')]
            if not set(labels)<=set(files):
                raise ValueError('Jeux regression : N236,N252,FULL')
            inputs=[(args.data_dir/files[label],label) for label in labels]
        for path,label in inputs:
            cases.extend((path,label,'diameter_nm',model,size) for size in sizes for model in reg_models)
    if args.task in ('all','classification'):
        clf_file=args.clf_file or args.data_dir/'dataset_258_coherent.xlsx'
        cases.extend((clf_file,'CLF',target,model,size) for target in targets for size in sizes for model in clf_models)
    if not cases:
        raise ValueError('Aucun calcul demande')
    if len(cases)!=len(set((str(p),label,target,model,size) for p,label,target,model,size in cases)):
        raise ValueError('Combinaisons dupliquees dans les arguments')
    hashes={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in {case[0] for case in cases}}
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                  scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,joblib=joblib.__version__)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='output'}
    code_hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('optimize.py','models.py','protocol.py')}
    signature=dict(config=config,data_hashes=hashes,features=features,versions=versions,code_hashes=code_hashes,actual_xgb_device=device)
    fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    out=args.output or HERE/'results'/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_UTC')
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if old['fingerprint']!=fingerprint:
            raise ValueError('Ce dossier contient un autre protocole, code, environnement ou fichier de donnees. Choisir un nouveau --output.')
    else:
        write_json(manifest,dict(fingerprint=fingerprint,created_utc=datetime.now(timezone.utc).isoformat(),
            **signature,interpretation='Evaluation exploratoire sur jeux deja prepares. La CV imbriquee ne corrige pas la selection anterieure des donnees selon leur cible.'))
    outer_searches=args.outer_folds*args.outer_repeats+1
    fits_per_case=outer_searches*(args.trials*args.inner_folds+1)
    print(f'{len(cases)} combinaisons ; environ {len(cases)*fits_per_case:,} ajustements. Sortie : {out}',flush=True)
    if args.smoke_test:
        print('MODE TEST RAPIDE : les scores ne sont pas des resultats pour le paper.',flush=True)
    summaries=[]
    for case in cases:
        summaries.append(evaluate_case(*case,features,device,args,out))
        pd.DataFrame(summaries).to_csv(out/'summary_all_models.csv',index=False,encoding='utf-8-sig')
    print(f'Termine : {out / "summary_all_models.csv"}',flush=True)


if __name__=='__main__':
    main()
