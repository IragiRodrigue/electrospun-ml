"""Fixed-parameter 24-input benchmark. No SVR, KRR, DT or historical 15-input model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor,AdaBoostRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
from xgboost import XGBRegressor

ROOT=Path(__file__).resolve().parents[1]
FEATURES=json.loads((Path(__file__).parent/'features_24.json').read_text(encoding='utf-8'))
MODELS=['ETR','HGB','RF','GB','GB_HUBER','ADA','XGB']
NAMES={'Extra Trees':'ETR','HistGradientBoosting':'HGB','Random Forest':'RF','Gradient Boosting':'GB','GB Huber':'GB_HUBER','AdaBoost':'ADA','XGBoost':'XGB'}

def estimator(name):
    params=dict(random_state=42)
    return {
        'ETR':lambda:ExtraTreesRegressor(n_estimators=600,max_features=.55,min_samples_leaf=1,**params),
        'RF':lambda:RandomForestRegressor(n_estimators=600,max_features=.55,min_samples_leaf=1,**params),
        'GB_HUBER':lambda:GradientBoostingRegressor(loss='huber',n_estimators=400,learning_rate=.03,max_depth=3,subsample=.8,**params),
        'GB':lambda:GradientBoostingRegressor(loss='squared_error',n_estimators=350,learning_rate=.03,max_depth=3,subsample=.8,**params),
        'HGB':lambda:HistGradientBoostingRegressor(learning_rate=.03,max_iter=300,max_leaf_nodes=15,min_samples_leaf=5,**params),
        'ADA':lambda:AdaBoostRegressor(n_estimators=250,learning_rate=.05,**params),
        'XGB':lambda:XGBRegressor(n_estimators=400,max_depth=3,learning_rate=.03,subsample=.8,colsample_bytree=.8,reg_lambda=1.,objective='reg:squarederror',tree_method='hist',n_jobs=1,**params),
    }[name]()

def pipeline(name):
    return Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
                     ('scale',StandardScaler()),('model',TransformedTargetRegressor(regressor=estimator(name),func=np.log1p,inverse_func=np.expm1))])

def scores(y,p):
    p=np.clip(p,0,None)
    return dict(R2=r2_score(y,p),MAE=mean_absolute_error(y,p),RMSE=root_mean_squared_error(y,p))
