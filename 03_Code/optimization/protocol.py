"""Chargement, partitions et metriques : aucune selection de lignes selon leur erreur."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split, GroupShuffleSplit, KFold, StratifiedKFold,
    GroupKFold, StratifiedGroupKFold,
)
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix, make_scorer)


def load_data(path, target, features, group_col=None):
    path=Path(path)
    df=pd.read_csv(path) if path.suffix.lower()=='.csv' else pd.read_excel(path)
    missing=[f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f'{path.name} : descripteurs absents : {missing}. Utiliser un fichier avec les 24 descripteurs prepares.')
    if len(features)!=24 or len(set(features))!=24:
        raise ValueError('Il faut exactement 24 noms de variables distincts')
    if {'diameter_nm','bead_flag','bead_flag_clean','thick_flag'} & set(features):
        raise ValueError('Une cible ne doit pas appartenir aux entrees')
    if target=='bead_flag':
        source='bead_flag' if 'bead_flag' in df else 'bead_flag_clean'
        if source not in df:
            raise ValueError('Colonne bead_flag ou bead_flag_clean absente')
        y=pd.to_numeric(df[source],errors='coerce')
        valid=y.isin([0,1])  # 9 et les valeurs manquantes ne deviennent PAS des absences de billes.
    else:
        source='diameter_nm'
        y=pd.to_numeric(df[source],errors='coerce')
        valid=y.notna() & np.isfinite(y) & (y>=0)
        if target=='thick_flag':
            y=(y>=1000).astype(int)
    X=df[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    row_ids=np.flatnonzero(valid.to_numpy())
    groups=None
    if group_col:
        if group_col not in df:
            raise ValueError(f'Colonne de groupe absente : {group_col}')
        if df.loc[valid,group_col].isna().any():
            raise ValueError('Groupes manquants : renseigner la publication/le groupe pour chaque observation')
        groups=df.loc[valid,group_col].astype(str).to_numpy()
    y=y.loc[valid].to_numpy(dtype=int if target!='diameter_nm' else float)
    if target!='diameter_nm' and set(np.unique(y))!={0,1}:
        raise ValueError('La classification exige les deux classes 0 et 1')
    report=dict(source_file=str(path.resolve()),target=target,label_source=source,
                N_loaded=len(df),N_used=len(y),N_excluded=int((~valid).sum()),
                group_column=group_col,features=features,
                missing_values_in_features=int(X.loc[valid].isna().sum().sum()))
    if target!='diameter_nm':
        report['class_counts']={str(int(k)):int(v) for k,v in zip(*np.unique(y,return_counts=True))}
    if target=='bead_flag' and source=='bead_flag_clean':
        report['label_note']='Etiquettes deja nettoyees : impossible de retrouver les valeurs inconnues precedemment converties en 0.'
    return X.loc[valid].reset_index(drop=True),y,row_ids,groups,report


def holdout_indices(X,y,classification,test_size,seed,groups=None):
    if groups is not None:
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=test_size,random_state=seed).split(X,y,groups))
        assert not set(groups[tr]) & set(groups[te])
    else:
        strata=y if classification else pd.qcut(y,q=5,labels=False,duplicates='drop')
        tr,te=train_test_split(np.arange(len(y)),test_size=test_size,random_state=seed,stratify=strata)
    assert not set(tr)&set(te)
    if classification and (len(np.unique(y[tr]))!=2 or len(np.unique(y[te]))!=2):
        raise ValueError('Le holdout ne contient pas les deux classes dans TRAIN et TEST ; revoir les groupes ou le protocole')
    return tr,te


def cv_indices(X,y,classification,folds,seed,groups=None):
    if folds<2:
        raise ValueError('Il faut au moins deux plis')
    if classification and np.bincount(y.astype(int)).min()<folds:
        raise ValueError(f'Effectif minoritaire insuffisant pour {folds} plis. Reduire --inner-folds/--outer-folds.')
    if groups is not None:
        if len(np.unique(groups))<folds:
            raise ValueError('Nombre de groupes inferieur au nombre de plis')
        splitter=(StratifiedGroupKFold if classification else GroupKFold)(n_splits=folds,shuffle=True,random_state=seed)
        splits=list(splitter.split(X,y,groups))
    else:
        splitter=(StratifiedKFold if classification else KFold)(n_splits=folds,shuffle=True,random_state=seed)
        splits=list(splitter.split(X,y))
    for a,b in splits:
        assert not set(a)&set(b)
        if groups is not None:
            assert not set(groups[a])&set(groups[b])
        if classification and (len(np.unique(y[a]))<2 or len(np.unique(y[b]))<2):
            raise ValueError('Un pli ne contient qu une classe. Revoir le nombre de plis ou les groupes.')
        if len(b)<2:
            raise ValueError('Un pli de validation contient moins de deux observations')
    return splits


def clipped_r2(y,pred):
    return r2_score(y,np.clip(pred,0,None))


def clipped_mae(y,pred):
    return mean_absolute_error(y,np.clip(pred,0,None))


def search_scorer(classification,objective):
    if classification:
        if objective=='f1':
            return make_scorer(f1_score,zero_division=0)
        return objective
    return make_scorer(clipped_r2) if objective=='r2' else make_scorer(clipped_mae,greater_is_better=False)


def predict_values(model,X,classification):
    pred=model.predict(X)
    if not classification:
        pred=np.clip(pred,0,None)
        return pred,None
    if hasattr(model,'predict_proba'):
        classes=list(model.classes_)
        score=model.predict_proba(X)[:,classes.index(1)]
    else:
        score=model.decision_function(X)
    return pred,score


def metrics(y,pred,classification,score=None):
    if not np.isfinite(pred).all():
        raise ValueError('Predictions non finies')
    if not classification:
        return dict(R2=float(r2_score(y,pred)),MAE_nm=float(mean_absolute_error(y,pred)),
                    RMSE_nm=float(np.sqrt(mean_squared_error(y,pred))))
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Accuracy=float(accuracy_score(y,pred)),Balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                F1=float(f1_score(y,pred,zero_division=0)),Precision=float(precision_score(y,pred,zero_division=0)),
                Recall=float(recall_score(y,pred,zero_division=0)),ROC_AUC=float(roc_auc_score(y,score)),
                TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def save_splits(path,splits,source_ids):
    rows=[]
    for fold,(a,b) in enumerate(splits,1):
        for role,indices in [('FIT',a),('VALIDATION',b)]:
            rows.extend(dict(fold=fold,role=role,row_id=int(source_ids[i]),excel_row=int(source_ids[i])+2) for i in indices)
    pd.DataFrame(rows).to_csv(path,index=False)


def json_default(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=json_default,allow_nan=False),encoding='utf-8')
