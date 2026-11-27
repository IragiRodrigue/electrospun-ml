"""Modeles et espaces de recherche : toutes les transformations sont dans le pipeline."""
import json
import warnings
import numpy as np
from scipy.stats import loguniform, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor, ExtraTreesClassifier, RandomForestRegressor,
    RandomForestClassifier, HistGradientBoostingRegressor,
    HistGradientBoostingClassifier, GradientBoostingRegressor,
    GradientBoostingClassifier, AdaBoostRegressor, AdaBoostClassifier,
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor, XGBClassifier

REG_MODELS=('ETR','HGB','RF','GB','GB_HUBER','ADA','XGB')
CLF_MODELS=('GB','SVC','RF','ETR','HGB','ADA','XGB','LR')


def choose_device(requested):
    """Verifie le dispositif reel, y compris lorsque XGBoost se replie sur CPU."""
    if requested=='cpu':
        return 'cpu', 'CPU demande explicitement'
    try:
        probe=XGBRegressor(n_estimators=1,max_depth=1,tree_method='hist',device='cuda',n_jobs=1)
        with warnings.catch_warnings(record=True):
            probe.fit(np.arange(96,dtype=np.float32).reshape(32,3),np.arange(32,dtype=np.float32))
        actual=json.loads(probe.get_booster().save_config())['learner']['generic_param']['device']
        if actual.startswith('cuda'):
            return 'cuda', f'GPU XGBoost verifie : {actual}'
        reason=f'XGBoost utilise {actual} apres le test CUDA'
    except Exception as exc:
        reason=f'{type(exc).__name__}: {exc}'
    if requested=='cuda':
        raise RuntimeError('GPU CUDA demande mais indisponible. '+reason)
    return 'cpu', 'CUDA indisponible ; utilisation CPU. '+reason


def build_model(name, classification, device, seed, smoke=False):
    common=dict(random_state=seed)
    if name in ('ETR','RF'):
        cls = ((ExtraTreesClassifier if classification else ExtraTreesRegressor)
               if name=='ETR' else
               (RandomForestClassifier if classification else RandomForestRegressor))
        est=cls(n_jobs=1,**common)
        space=dict(n_estimators=[200,400,600,1000],max_depth=[None,3,5,8,12,20],
                   min_samples_leaf=[1,2,3,5,8],min_samples_split=[2,4,8,12],
                   max_features=uniform(.25,.75),bootstrap=[False,True])
        if classification:
            space['class_weight']=[None,'balanced']
    elif name=='HGB':
        cls=HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
        # Pas de validation interne cachee : le budget est choisi par la CV interne explicite.
        est=cls(early_stopping=False,**common)
        space=dict(max_iter=[100,200,400,800],learning_rate=loguniform(.005,.2),
                   max_leaf_nodes=[7,15,31],max_depth=[None,3,5,8],
                   min_samples_leaf=[3,5,10,15,20],l2_regularization=loguniform(1e-5,20))
        if classification:
            space['class_weight']=[None,'balanced']
    elif name in ('GB','GB_HUBER'):
        if classification and name=='GB_HUBER':
            raise ValueError('GB_HUBER est reserve a la regression')
        est=(GradientBoostingClassifier(**common) if classification else
             GradientBoostingRegressor(loss='huber' if name=='GB_HUBER' else 'squared_error',**common))
        space=dict(n_estimators=[100,200,400,800],learning_rate=loguniform(.005,.2),
                   max_depth=[1,2,3,4,5],min_samples_leaf=[1,2,4,8],
                   subsample=uniform(.6,.4),max_features=[None,.5,.75])
        if name=='GB_HUBER':
            space['alpha']=uniform(.8,.18)
    elif name=='ADA':
        tree=(DecisionTreeClassifier if classification else DecisionTreeRegressor)(random_state=seed)
        est=(AdaBoostClassifier if classification else AdaBoostRegressor)(estimator=tree,**common)
        space=dict(n_estimators=[50,100,200,400,600],learning_rate=loguniform(.01,1),
                   estimator__max_depth=[1,2,3,4,5],estimator__min_samples_leaf=[1,2,4,8])
        if not classification:
            space['loss']=['linear','square','exponential']
    elif name in ('SVR','SVC'):
        if (name=='SVC') != classification:
            raise ValueError('SVC = classification ; SVR = regression')
        # Le score ROC-AUC utilise decision_function pour SVC : aucune calibration sur TEST.
        est=SVC(kernel='rbf',probability=False) if classification else SVR(kernel='rbf')
        space=dict(C=loguniform(.1,1e4),gamma=loguniform(1e-5,1))
        if classification:
            space['class_weight']=[None,'balanced']
        else:
            space['epsilon']=loguniform(.001,.5)  # unite de log1p(diametre)
    elif name=='XGB':
        est=(XGBClassifier(objective='binary:logistic',eval_metric='logloss',**common)
             if classification else XGBRegressor(objective='reg:squarederror',**common))
        est.set_params(tree_method='hist',device=device,n_jobs=1)
        space=dict(n_estimators=[100,200,400,800,1200],max_depth=[1,2,3,4,5,6],
                   learning_rate=loguniform(.005,.2),min_child_weight=loguniform(1,20),
                   subsample=uniform(.6,.4),colsample_bytree=uniform(.5,.5),
                   reg_lambda=loguniform(.001,100),reg_alpha=loguniform(1e-8,10),
                   gamma=uniform(0,3))
        if classification:
            space['scale_pos_weight']=[1.,2.,4.,8.]
    elif name=='LR' and classification:
        est=LogisticRegression(max_iter=5000,random_state=seed)
        space=dict(C=loguniform(.001,100),class_weight=[None,'balanced'])
    else:
        raise ValueError(f'Modele non reconnu : {name}')

    if smoke:
        minimal={}
        if name in ('ETR','RF','GB','GB_HUBER','ADA','XGB'):
            minimal['n_estimators']=[20]
        if name in ('ETR','RF','GB','GB_HUBER','XGB'):
            minimal['max_depth']=[3]
        if name=='HGB':
            minimal.update(max_iter=[20],min_samples_leaf=[5],max_leaf_nodes=[7])
        if name=='ADA':
            minimal['estimator__max_depth']=[2]
        if name in ('SVR','SVC'):
            minimal.update(C=[3.],gamma=['scale'])
        if name=='LR':
            minimal['C']=[1.]
        space=minimal

    prefix='model__' if classification else 'model__regressor__'
    if not classification:
        est=TransformedTargetRegressor(regressor=est,func=np.log1p,inverse_func=np.expm1)
    pipe=Pipeline([
        ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler()),('model',est),
    ])
    return pipe,{prefix+k:v for k,v in space.items()}
