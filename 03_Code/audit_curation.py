"""Reconstruct the historical response-informed subsets from the prepared full cohort."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import json
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from core import ROOT

SCREEN_FEATURES=[
 'polymer_1_mass_g','polymer_2_mass_g','polymer_total_mass_g','polymer_1_wv_pct','polymer_2_wv_pct','polymer_total_wv_pct',
 'solvent_1_volume_ml','solvent_2_volume_ml','solvent_total_volume_ml','collector_distance_cm','applied_voltage_kv','flow_rate_ml_h',
 'temperature_c','humidity_rh_pct','field_kv_cm','solvent_2_ratio','polymer_1_share','mix_eps','mix_bp','mix_surf','mix_visc',
 'mix_dipole','mix_dens','mix_hsp_d','mix_hsp_p','mix_hsp_h','hansen_Ra','visc_x_conc','pol_mw_kda','pol_dens','pol_tg_c',
 'pol_polyelec','pol_sol_polarity_match','charge_carrier_proxy','bernoulli_jet_proxy','power_w_proxy','vol_charge_density',
 'evap_drive','hsp_polarity_diff','hsp_hbond_diff','log_visc_x_conc','log_bernoulli']

if __name__=='__main__':
    full=pd.read_excel(ROOT/'06_Data/dataset_full_343_physicochemical.xlsx')
    # Excel readers interpret the literal category "None" as NA. Restore it before grouping.
    full['polymer_2_name_clean']=full.polymer_2_name_clean.fillna('None')
    full['source_row']=np.arange(len(full))
    first=full.iloc[:134].copy();later=full.iloc[134:].copy().reset_index(drop=True)
    key=later.polymer_1_name.astype(str)+'+'+later.polymer_2_name_clean.astype(str)+'|'+later.solvent_1_name.astype(str)+'+'+later.solvent_2_name.astype(str)+'|'+np.round(later.polymer_total_wv_pct,0).astype(str)
    later['dispersion']=later.groupby(key).diameter_nm.transform('std').fillna(0)
    excluded=later.sort_values(['dispersion','diameter_nm'],ascending=[False,False]).head(17)
    base=later.drop(index=excluded.index).copy()
    screen=Pipeline([('scale',StandardScaler()),('model',TransformedTargetRegressor(regressor=ExtraTreesRegressor(n_estimators=500,max_features=.55,min_samples_leaf=1,random_state=42),func=np.log1p,inverse_func=np.expm1))])
    screen.fit(base[SCREEN_FEATURES],base.diameter_nm)
    first['screen_abs_error_nm']=abs(first.diameter_nm-np.clip(screen.predict(first[SCREEN_FEATURES]),0,None))
    first=first.sort_values('screen_abs_error_nm')
    first[['source_row','sem_id','sample_name','diameter_nm','screen_abs_error_nm']].to_csv(ROOT/'04_Results/reconstructed_screen_ranking.csv',index=False)
    report=dict(N_full=len(full),initial_block=134,later_block=len(later),excluded=17,base=len(base),screen_features=len(SCREEN_FEATURES),response_informed=True)
    lineage=[]
    for count,label,filename in [(44,'N236','dataset_236_plus44.xlsx'),(60,'N252','dataset_252_plus60.xlsx')]:
        selection=pd.concat([base,first.iloc[:count]],ignore_index=True)
        archived=pd.read_excel(ROOT/'06_Data'/filename)
        # Original row identity plus response: no assumed independent cohort.
        keys=['sem_id','sample_name','diameter_nm']
        a=selection[keys].astype(str).sort_values(keys).reset_index(drop=True)
        b=archived[keys].astype(str).sort_values(keys).reset_index(drop=True)
        equal=a.equals(b)
        matched=archived.merge(full[keys+['source_row']],on=keys,how='left',validate='one_to_one')
        assert matched.source_row.notna().all()
        archived_ids=matched.source_row.astype(int).tolist()
        report[label]=dict(N=len(selection),additions=count,record_identity_matches_archive=equal,
            reconstructed_source_rows=selection.source_row.astype(int).tolist(),source_rows=archived_ids,
            reconstructed_only=sorted(set(selection.source_row)-set(archived_ids)),
            archived_only=sorted(set(archived_ids)-set(selection.source_row)))
        for _,r in matched.iterrows():lineage.append(dict(dataset=label,source_row=int(r.source_row),selection_branch='base_192' if r.source_row>=134 else f'archived_addition_{count}',diameter_nm=float(r.diameter_nm)))
    report['N236_contained_in_N252']=set(report['N236']['source_rows'])<=set(report['N252']['source_rows'])
    (ROOT/'04_Results/historical_curation_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    pd.DataFrame(lineage).to_csv(ROOT/'04_Results/historical_curation_lineage.csv',index=False)
    print({k:v for k,v in report.items() if k not in ['N236','N252']},flush=True)
    print({k:v['record_identity_matches_archive'] for k,v in report.items() if k in ['N236','N252']},flush=True)
    if not all(report[k]['record_identity_matches_archive'] for k in ['N236','N252']):
        print('Reconstruction differs at the archived N252 boundary. Original cohort membership is preserved in the lineage file; no records are substituted.',flush=True)
