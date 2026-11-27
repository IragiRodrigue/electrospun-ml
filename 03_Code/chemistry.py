import numpy as np
import pandas as pd

solvent_props = {
    'HFIP': {'eps': 16.7, 'bp': 58.2,  'surf': 16.1, 'visc': 1.65, 'dipole': 2.05, 'dens': 1.596, 'hsp_d': 17.2, 'hsp_p': 4.5,  'hsp_h': 14.7},
    'DMF':  {'eps': 36.7, 'bp': 153.0, 'surf': 37.1, 'visc': 0.92, 'dipole': 3.82, 'dens': 0.944, 'hsp_d': 17.4, 'hsp_p': 13.7, 'hsp_h': 11.3},
    'CHF':  {'eps': 4.81, 'bp': 61.2,  'surf': 27.5, 'visc': 0.54, 'dipole': 1.04, 'dens': 1.489, 'hsp_d': 17.8, 'hsp_p': 3.1,  'hsp_h': 5.7},
    'TFE':  {'eps': 26.7, 'bp': 74.0,  'surf': 21.1, 'visc': 1.78, 'dipole': 2.52, 'dens': 1.383, 'hsp_d': 15.4, 'hsp_p': 8.3,  'hsp_h': 16.4},
    'DCM':  {'eps': 8.93, 'bp': 39.6,  'surf': 26.5, 'visc': 0.41, 'dipole': 1.60, 'dens': 1.326, 'hsp_d': 18.2, 'hsp_p': 6.3,  'hsp_h': 6.1},
    'THF':  {'eps': 7.58, 'bp': 66.0,  'surf': 26.4, 'visc': 0.46, 'dipole': 1.75, 'dens': 0.889, 'hsp_d': 16.8, 'hsp_p': 5.7,  'hsp_h': 8.0},
    'AA':   {'eps': 6.20, 'bp': 118.1, 'surf': 27.6, 'visc': 1.13, 'dipole': 1.74, 'dens': 1.049, 'hsp_d': 14.5, 'hsp_p': 8.0,  'hsp_h': 13.5},
    'FA':   {'eps': 58.5, 'bp': 100.8, 'surf': 37.6, 'visc': 1.61, 'dipole': 1.41, 'dens': 1.220, 'hsp_d': 14.3, 'hsp_p': 11.9, 'hsp_h': 16.6},
    'LA':   {'eps': 22.0, 'bp': 122.0, 'surf': 35.0, 'visc': 3.60, 'dipole': 2.10, 'dens': 1.209, 'hsp_d': 17.0, 'hsp_p': 12.1, 'hsp_h': 23.3},
    'DMC':  {'eps': 3.09, 'bp': 90.0,  'surf': 28.5, 'visc': 0.59, 'dipole': 0.91, 'dens': 1.069, 'hsp_d': 15.5, 'hsp_p': 3.9,  'hsp_h': 9.7},
    'DMSO': {'eps': 46.7, 'bp': 189.0, 'surf': 43.5, 'visc': 1.99, 'dipole': 3.96, 'dens': 1.100, 'hsp_d': 18.4, 'hsp_p': 16.4, 'hsp_h': 10.2},
    'DMK':  {'eps': 20.7, 'bp': 56.0,  'surf': 25.2, 'visc': 0.31, 'dipole': 2.88, 'dens': 0.784, 'hsp_d': 15.5, 'hsp_p': 10.4, 'hsp_h': 7.0},
}

pol_props = {
    'PCL':     {'mw_kda': 80.0, 'dens': 1.145, 'tg_c': -60.0, 'polyelec': 0.0, 'hsp_d': 17.0, 'hsp_p': 4.8,  'hsp_h': 8.3},
    'Gelatin': {'mw_kda': 75.0, 'dens': 1.350, 'tg_c': 180.0, 'polyelec': 1.0, 'hsp_d': 17.5, 'hsp_p': 14.0, 'hsp_h': 18.5},
    'None':    {'mw_kda': 0.0,  'dens': 0.0,   'tg_c': 0.0,   'polyelec': 0.0, 'hsp_d': 0.0,  'hsp_p': 0.0,  'hsp_h': 0.0}
}

def build_phys(d):
    out = d.copy()
    out['polymer_2_name_clean'] = out['polymer_2_name'].fillna('None')
    out['field_kv_cm'] = out['applied_voltage_kv'] / out['collector_distance_cm'].replace(0, np.nan)
    out['solvent_2_ratio'] = out['solvent_2_volume_ml'] / out['solvent_total_volume_ml'].replace(0, np.nan)
    out['polymer_1_share'] = out['polymer_1_mass_g'] / out['polymer_total_mass_g'].replace(0, np.nan)
    f1 = out['solvent_1_volume_ml'] / out['solvent_total_volume_ml'].replace(0, np.nan)
    f2 = out['solvent_2_volume_ml'] / out['solvent_total_volume_ml'].replace(0, np.nan)
    for k in ['eps', 'bp', 'surf', 'visc', 'dipole', 'dens', 'hsp_d', 'hsp_p', 'hsp_h']:
        p1 = out['solvent_1_name'].map(lambda s: solvent_props.get(s, solvent_props['HFIP'])[k])
        p2 = out['solvent_2_name'].map(lambda s: solvent_props.get(s, solvent_props['HFIP'])[k])
        out[f'mix_{k}'] = np.exp(f1 * np.log(p1) + f2 * np.log(p2)) if k == 'visc' else (f1 * p1 + f2 * p2)
    w1 = out['polymer_1_mass_g'] / out['polymer_total_mass_g'].replace(0, np.nan)
    w2 = out['polymer_2_mass_g'] / out['polymer_total_mass_g'].replace(0, np.nan)
    for k in ['mw_kda', 'dens', 'tg_c', 'polyelec', 'hsp_d', 'hsp_p', 'hsp_h']:
        p1 = out['polymer_1_name'].map(lambda p: pol_props.get(p, pol_props['None'])[k])
        p2 = out['polymer_2_name_clean'].map(lambda p: pol_props.get(p, pol_props['None'])[k])
        out[f'pol_{k}'] = w1 * p1 + w2 * p2
    out['hansen_Ra'] = np.sqrt(4 * (out['mix_hsp_d'] - out['pol_hsp_d'])**2 + (out['mix_hsp_p'] - out['pol_hsp_p'])**2 + (out['mix_hsp_h'] - out['pol_hsp_h'])**2)
    out['visc_x_conc'] = out['mix_visc'] * (out['polymer_total_wv_pct'] ** 2)
    out['pol_sol_polarity_match'] = np.abs(out['pol_polyelec'] * 30.0 - out['mix_eps'])
    out['charge_carrier_proxy'] = out['pol_polyelec'] * out['mix_eps'] * out['field_kv_cm']
    out['bernoulli_jet_proxy'] = (out['mix_visc'] * out['polymer_total_wv_pct']**2) / (out['field_kv_cm'] * out['mix_eps'] + 1e-6)
    out['power_w_proxy'] = out['applied_voltage_kv'] * out['flow_rate_ml_h']
    out['vol_charge_density'] = (out['applied_voltage_kv'] * out['mix_eps']) / (out['collector_distance_cm'] * out['flow_rate_ml_h'] + 1e-6)
    out['evap_drive'] = out['temperature_c'] / (out['mix_bp'] + 273.15) * (100.0 - out['humidity_rh_pct'].clip(0, 99)) / 100.0
    out['hsp_polarity_diff'] = np.abs(out['mix_hsp_p'] - out['pol_polyelec'] * 14.0)
    out['hsp_hbond_diff'] = np.abs(out['mix_hsp_h'] - out['pol_polyelec'] * 18.5)
    out['log_visc_x_conc'] = np.log1p(out['visc_x_conc'].clip(0, None))
    out['log_bernoulli'] = np.log1p(out['bernoulli_jet_proxy'].clip(0, None))
    return out
