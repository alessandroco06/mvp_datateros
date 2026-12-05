import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, OneHotEncoder
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

# Carpeta para guardar modelos entrenados (.joblib)
os.makedirs('modelos', exist_ok=True)

# ==========================================================
# 1. CARGA Y CONFIGURACIÓN BASE
# ==========================================================
train = pd.read_csv('datos/train.csv').rename(columns={'ANTIGÜEDAD_SF': 'ANTIGUEDAD_SF'})
test  = pd.read_csv('datos/test.csv').rename(columns={'ANTIGÜEDAD_SF': 'ANTIGUEDAD_SF'})
sub   = pd.read_csv('datos/plantilla_envio.csv')

CAT_COLS = [
    'PEOR_CALIFICACION_RCC_ULT12M', 'GENERO',
    'ESTADO_CIVIL', 'TIPO_VIVIENDA', 'NIVEL_EDUCATIVO'
]
meses = ['2025-05-31', '2025-06-30', '2025-07-31', '2025-08-31']
mes_map = {m: i for i, m in enumerate(meses)}
train['_mes_i'] = train['FECHA'].map(mes_map)
test['_mes_i']  = 4
for df in (train, test):
    df['_antig_sf_orig']  = (df['ANTIGUEDAD_SF'] - df['_mes_i']).round(0)
    df['_antig_ent_orig'] = (df['ANTIGUEDAD_PRIMER_DESEM_ENT'] - df['_mes_i']).round(0)

def hash_cols(df, cols):
    tmp = df[cols].astype(object).fillna('NA').astype(str)
    return pd.util.hash_pandas_object(tmp, index=False).values

K_PASS1 = ['GENERO', 'ESTADO_CIVIL', 'TIPO_VIVIENDA', 'NIVEL_EDUCATIVO', 'INGRESO', '_antig_sf_orig']
K_PASS2 = K_PASS1 + ['EDAD']
K_PASS3 = K_PASS1 + ['_antig_ent_orig']
K_PASS4 = ['GENERO', '_antig_sf_orig', 'MONTO_DESEMBOLSADO_ENT', 'TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL', 'TASA_MIN_ENT']
K_PASS5 = ['GENERO', 'EDAD', 'MONTO_DESEMBOLSADO_ENT', 'TASA_MIN_ENT', 'PLAZO_MESES_MIN_ORI']

def match_multipase_clean(df_curr, df_prev, num_cols, use_p45=False):
    out = pd.DataFrame(np.nan, index=df_curr.index, columns=num_cols, dtype=float)
    out['_matched'] = 0.0
    rem_curr, rem_prev = df_curr.index.copy(), df_prev.index.copy()

    passes = [(K_PASS1, False), (K_PASS2, False), (K_PASS3, False)]
    if use_p45:
        passes += [(K_PASS4, True), (K_PASS5, True)]

    for key_cols, require_hist in passes:
        if len(rem_curr) == 0 or len(rem_prev) == 0:
            break
        if require_hist:
            rc = rem_curr[df_curr.loc[rem_curr, 'MONTO_DESEMBOLSADO_ENT'].notnull()]
            rp = rem_prev[df_prev.loc[rem_prev, 'MONTO_DESEMBOLSADO_ENT'].notnull()]
        else:
            rc, rp = rem_curr, rem_prev
        if len(rc) == 0 or len(rp) == 0:
            continue

        hc = pd.Series(hash_cols(df_curr.loc[rc], key_cols), index=rc)
        hp = pd.Series(hash_cols(df_prev.loc[rp], key_cols), index=rp)
        uc, up = hc[~hc.duplicated(keep=False)], hp[~hp.duplicated(keep=False)]
        common = np.intersect1d(uc.values, up.values)
        if len(common) == 0:
            continue
        map_p = pd.Series(up.index.values, index=up.values)
        m_curr = uc[uc.isin(common)].index
        m_prev = map_p.loc[uc.loc[m_curr].values].values

        # Filtro estricto de edad para Pases 4-5 (elimina falsos emparejamientos)
        if require_hist:
            d_ed = df_curr.loc[m_curr, 'EDAD'].to_numpy(dtype=float) - df_prev.loc[m_prev, 'EDAD'].to_numpy(dtype=float)
            ok = (d_ed >= 0) & (d_ed <= 1)
            m_curr = m_curr[ok]
            m_prev = m_prev[ok]
            if len(m_curr) == 0:
                continue

        out.loc[m_curr, num_cols] = df_prev.loc[m_prev, num_cols].to_numpy(dtype=float)
        out.loc[m_curr, '_matched'] = 1.0
        rem_curr = rem_curr.difference(m_curr)
        rem_prev = rem_prev.difference(m_prev)
    return out

def crear_features_base(df):
    df = df.copy()
    eps = 1e-5
    df['flag_nulo_hist_ent'] = df['MONTO_DESEMBOLSADO_ENT'].isnull().astype(int)
    for m in ['6M', '12M', '24M']:
        std_col, cv_col = f'SALDO_STDDEV_ENT_ULT{m}', f'SALDO_COEF_VAR_ENT_ULT{m}'
        df[f'SALDO_PROM_EST_{m}'] = np.where(df[cv_col] > eps, df[std_col] / df[cv_col], np.nan)
    df['RATIO_SALDO_ACTUAL_VS_6M']  = df['SALDO_VIGENTE'] / (df['SALDO_PROM_EST_6M'] + 1)
    df['RATIO_SALDO_6M_VS_12M']     = df['SALDO_PROM_EST_6M'] / (df['SALDO_PROM_EST_12M'] + 1)
    df['RATIO_SALDO_12M_VS_24M']    = df['SALDO_PROM_EST_12M'] / (df['SALDO_PROM_EST_24M'] + 1)
    df['AMORTIZACION_ULT6M']        = df['SALDO_PROM_EST_6M'] - df['SALDO_VIGENTE']
    df['PCT_AMORTIZACION_6M']       = df['AMORTIZACION_ULT6M'] / (df['SALDO_PROM_EST_6M'] + 1)
    df['PCT_CUOTAS_PAGADAS']        = df['NRO_CUO_PAG_MIN'] / (df['PLAZO_MESES_MIN_ORI'] + 1)
    df['PCT_MESES_PENDIENTES']      = df['MESES_PENDIENTES_MAX'] / (df['PLAZO_MESES_MIN_ORI'] + 1)
    df['RATIO_SALDO_VS_DESEMBOLSO'] = df['SALDO_VIGENTE'] / (df['MONTO_DESEMBOLSADO_ENT'] + 1)
    df['SALDO_POR_CREDITO_ACTUAL']  = df['SALDO_VIGENTE'] / (df['NRO_CREDITOS_ACTUAL_ENT'] + 1)
    df['SALDO_VS_TICKET_PROM']      = df['SALDO_VIGENTE'] / (df['TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL'] + 1)
    df['DEUDA_COMPETENCIA']         = (df['SALCAP_TOT_RCC'] - df['SALDO_VIGENTE']).clip(lower=0)
    df['APALANCAMIENTO_RCC']        = df['SALCAP_TOT_RCC'] / (df['INGRESO'] + 1)
    df['APALANCAMIENTO_ENT']        = df['SALDO_VIGENTE'] / (df['INGRESO'] + 1)
    df['USO_TC_VS_INGRESO']         = df['MTOUSO_TARJETA_RCC'] / (df['INGRESO'] + 1)
    df['SHARE_CONSUMO_RCC']         = df['SALDO_CONSUMO_PROM_RCC_ULT3M'] / (df['SALCAP_TOT_RCC'] + 1)
    df['SHARE_CONVENIO_RCC']        = df['SALDO_CONVENIO_PROM_RCC_ULT12M'] / (df['SALCAP_TOT_RCC'] + 1)
    df['SOW_CALCULADO']             = df['SALDO_VIGENTE'] / (df['SALCAP_TOT_RCC'] + 1)
    df['DIFF_SOW']                  = df['SOW_ENT'] - df['SOW_CALCULADO']
    df['VAR_SHARE_CMAC_3M']         = df['SALDO_CMAC_ENTRE_SALDOTOT'] - df['SALDO_CMAC_ENTRE_SALDOTOT_3M']
    df['FRECUENCIA_DESEMBOLSOS']    = df['NRO_DESEMBOLSOS_ENT_ULT60M'] / (df['NRO_MESES_ACTIVO_ENT_ULT60M'] + 1)
    df['FIDELIDAD_ENT_VS_SF']       = df['ANTIGUEDAD_PRIMER_DESEM_ENT'] / (df['ANTIGUEDAD_SF'] + 1)
    df['RANGO_TASA_ENT']            = df['TASA_MAX_ENT'] - df['TASA_MIN_ENT']
    df['RATIO_TASA_ACTUAL_VS_MAX']  = df['TASA_MAXIMA_ACTUAL_ENT'] / (df['TASA_MAX_ENT'] + eps)
    df['PCT_ENTIDADES_CON_TC']      = df['NROENT_USO_TARJ_RCC'] / (df['NROENT_TOT_RCC'] + 1)
    df['TIENE_USO_TC']              = (df['MTOUSO_TARJETA_RCC'] > 0).astype(int)
    df['MTO_TC_POR_ENTIDAD']        = df['MTOUSO_TARJETA_RCC'] / (df['NROENT_USO_TARJ_RCC'] + 1)
    df['SHARE_TC_EN_RCC']           = df['MTOUSO_TARJETA_RCC'] / (df['SALCAP_TOT_RCC'] + 1)
    df['SHARE_TC_EN_CONSUMO']       = df['MTOUSO_TARJETA_RCC'] / (df['SALDO_CONSUMO_PROM_RCC_ULT3M'] + 1)
    df['CONSUMO_POR_ENT_3M']        = df['SALDO_CONSUMO_PROM_RCC_ULT3M'] / (df['NROENT_DIR_CONSUMO_RCC_3M'] + 1)
    df['SALDO_POR_ENT_RCC']         = df['SALCAP_TOT_RCC'] / (df['NROENT_TOT_RCC'] + 1)
    df['RATIO_ENT_CONSUMO_VS_TOT']  = df['NROENT_DIR_CONSUMO_RCC_3M'] / (df['NROENT_TOT_RCC'] + 1)
    df['PROM_INC_VS_INGRESO']       = df['PROM_INC_RCC_ULT60M'] / (df['INGRESO'] + 1)
    df['PROM_INC_VS_SALCAP']        = df['PROM_INC_RCC_ULT60M'] / (df['SALCAP_TOT_RCC'] + 1)
    df['INTER_TC_X_ENT_CONSUMO']    = df['MTOUSO_TARJETA_RCC'] * df['NROENT_DIR_CONSUMO_RCC_3M']
    df['DEUDA_COMP_VS_INGRESO']     = df['DEUDA_COMPETENCIA'] / (df['INGRESO'] + 1)
    df['INTER_RATIOSALDO_X_TC']     = df['RATIOSALDO_RCC_3M'] * df['MTOUSO_TARJETA_RCC']
    df['INTER_RATIOSALDO_X_CONSUMO']= df['RATIOSALDO_RCC_3M'] * df['NROENT_DIR_CONSUMO_RCC_3M']
    df['CREC_RCC_VS_ENT']           = df['RATIOSALDO_RCC_3M'] - df['RATIO_SALDO_ACTUAL_VS_6M']
    df['RATIOSALDO_VS_SOW']         = df['RATIOSALDO_RCC_3M'] / (df['SOW_ENT'] + eps)
    df['PCT_VIDA_TRANSCURRIDA']     = df['MESES_VIG_CREORI_MIN'] / (df['PLAZO_MESES_MIN_ORI'] + 1)
    df['MESES_RESTANTES_CREORI']    = (df['PLAZO_MESES_MIN_ORI'] - df['MESES_VIG_CREORI_MIN']).clip(lower=0)
    df['RATIO_PLAZO_MIN_VS_PROM']   = df['PLAZO_MESES_MIN_ORI'] / (df['PLAZO_PROM_MESES_ENT'] + 1)
    df['DIFF_PLAZO_PROM_VS_MIN']    = df['PLAZO_PROM_MESES_ENT'] - df['PLAZO_MESES_MIN_ORI']
    df['RATIO_TASA_ACTUAL_VS_MIN']  = df['TASA_MAXIMA_ACTUAL_ENT'] / (df['TASA_MIN_ENT'] + eps)
    df['POSICION_TASA_ACTUAL']      = (df['TASA_MAXIMA_ACTUAL_ENT'] - df['TASA_MIN_ENT']) / (df['RANGO_TASA_ENT'] + eps)
    df['RATIO_ANTIGUEDAD_EDAD']     = df['ANTIGUEDAD_SF'] / (df['EDAD'] + 1)
    df['INGRESO_POR_EDAD']          = df['INGRESO'] / (df['EDAD'] + 1)
    df['INGRESO_POR_ANTIG_SF']      = df['INGRESO'] / (df['ANTIGUEDAD_SF'] + 1)
    df['RATIO_CV_6M_VS_TOTAL']      = df['SALDO_COEF_VAR_ENT_ULT6M'] / (df['SALDO_COEF_VAR_ENT_ULTTOTAL'] + eps)
    if 'AVANCE_CUO_TOT' in df.columns and 'AVANCE_MONTO_MAX' in df.columns:
        df['RATIO_AVANCE_CUO_MONTO'] = df['AVANCE_CUO_TOT'] / (df['AVANCE_MONTO_MAX'] + eps)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

DELTA_BASE = [
    'MTOUSO_TARJETA_RCC', 'SALDO_VIGENTE', 'SALCAP_TOT_RCC',
    'NROENT_DIR_CONSUMO_RCC_3M', 'NROENT_USO_TARJ_RCC', 'NROENT_TOT_RCC',
    'SALDO_CONSUMO_PROM_RCC_ULT3M', 'RATIOSALDO_RCC_3M', 'SOW_ENT',
    'NRO_DESEMBOLSOS_ENT_ULT60M', 'TASA_MAXIMA_ACTUAL_ENT',
    'NRO_CREDITOS_ACTUAL_ENT', 'PROM_INC_RCC_ULT60M'
]
LAG1_CORE  = ['MTOUSO_TARJETA_RCC', 'SALDO_VIGENTE', 'SALCAP_TOT_RCC', 'SOW_ENT', 'RATIOSALDO_RCC_3M', 'PROM_INC_RCC_ULT60M']
LAG1_EXTRA = ['NROENT_DIR_CONSUMO_RCC_3M', 'NROENT_USO_TARJ_RCC', 'SALDO_CONSUMO_PROM_RCC_ULT3M',
              'NRO_DESEMBOLSOS_ENT_ULT60M', 'TASA_MAXIMA_ACTUAL_ENT', 'DEUDA_COMPETENCIA']
EXTRA_BRING = ['INGRESO', 'DEUDA_COMPETENCIA']

def build_cred_dataset(use_p45=False):
    tr_ft = crear_features_base(train)
    te_ft = crear_features_base(test)
    tr_ft['_h_grp'] = hash_cols(train, K_PASS1)
    all_bring = DELTA_BASE + EXTRA_BRING

    def add_panel(curr, prev):
        out = curr.copy()
        new_comp_cols = ['D1M_TC_VS_ING', 'D1M_SALCAP_VS_ING', 'D1M_SALDO_VS_ING',
                         'D1M_DEUDA_COMP', 'DESEM_RECIENTE_1M', 'FUGA_COMP_1M',
                         'N_DELTAS_SUBE', 'N_DELTAS_BAJA']
        if use_p45:
            new_comp_cols += ['D1M_INGRESO', 'R1M_INGRESO']
        if prev is None:
            out['MATCH_1M'] = np.nan
            for c in DELTA_BASE:
                out[f'D1M_{c}'] = np.nan
                out[f'R1M_{c}'] = np.nan
            for c in LAG1_CORE + LAG1_EXTRA:
                out[f'LAG1_{c}'] = np.nan
            for c in new_comp_cols:
                out[c] = np.nan
            return out

        m1 = match_multipase_clean(out, prev, all_bring, use_p45=use_p45)
        out['MATCH_1M'] = m1['_matched'].values
        for c in DELTA_BASE:
            pv = m1[c].values
            out[f'D1M_{c}'] = out[c].values - pv
            out[f'R1M_{c}'] = out[c].values / (np.abs(pv) + 1.0)
        for c in LAG1_CORE + LAG1_EXTRA:
            out[f'LAG1_{c}'] = m1[c].values

        out['D1M_TC_VS_ING']    = out['D1M_MTOUSO_TARJETA_RCC'] / (out['INGRESO'] + 1.0)
        out['D1M_SALCAP_VS_ING']= out['D1M_SALCAP_TOT_RCC'] / (out['INGRESO'] + 1.0)
        out['D1M_SALDO_VS_ING'] = out['D1M_SALDO_VIGENTE'] / (out['INGRESO'] + 1.0)
        out['D1M_DEUDA_COMP']   = out['DEUDA_COMPETENCIA'].values - m1['DEUDA_COMPETENCIA'].values
        out['DESEM_RECIENTE_1M']= ((out['D1M_NRO_DESEMBOLSOS_ENT_ULT60M'] > 0) | (out['D1M_SALDO_VIGENTE'] > 1000)).astype(float)
        out['FUGA_COMP_1M']     = ((out['D1M_DEUDA_COMP'] > 500) & (out['D1M_SALDO_VIGENTE'] <= 0)).astype(float)
        inc_cols = ['D1M_MTOUSO_TARJETA_RCC', 'D1M_SALCAP_TOT_RCC', 'D1M_NROENT_DIR_CONSUMO_RCC_3M', 'D1M_NROENT_USO_TARJ_RCC', 'D1M_DEUDA_COMP']
        out['N_DELTAS_SUBE'] = sum((out[c] > 0).astype(float) for c in inc_cols)
        out['N_DELTAS_BAJA'] = sum((out[c] < 0).astype(float) for c in inc_cols)
        out.loc[out['MATCH_1M'] == 0, ['DESEM_RECIENTE_1M', 'FUGA_COMP_1M', 'N_DELTAS_SUBE', 'N_DELTAS_BAJA']] = np.nan
        if use_p45:
            out['D1M_INGRESO'] = out['INGRESO'].values - m1['INGRESO'].values
            out['R1M_INGRESO'] = out['INGRESO'].values / (np.abs(m1['INGRESO'].values) + 1.0)
        out.replace([np.inf, -np.inf], np.nan, inplace=True)
        return out

    partes = []
    for i, m in enumerate(meses):
        curr = tr_ft[tr_ft['FECHA'] == m]
        prev = tr_ft[tr_ft['FECHA'] == meses[i-1]] if i > 0 else None
        partes.append(add_panel(curr, prev))
    full = pd.concat(partes, ignore_index=True)
    te_f = add_panel(te_ft, tr_ft[tr_ft['FECHA'] == '2025-08-31'])

    # Peer-Group global limpio (train+test)
    all_c = pd.concat([full.assign(_is_te=0), te_f.assign(_is_te=1)], ignore_index=True)
    ing_q, ing_bins = pd.qcut(all_c['INGRESO'], q=10, labels=False, duplicates='drop', retbins=True)
    all_c['_ING_BIN'] = ing_q.fillna(-1).astype(int).astype(str)
    all_c['_CALIF_S'] = all_c['PEOR_CALIFICACION_RCC_ULT12M'].astype(object).fillna('NA').astype(str)
    all_c['_GRP_CI']  = all_c['_CALIF_S'] + '_' + all_c['_ING_BIN']
    pg_means = {}
    for gcol, vcols in [('_ING_BIN', ['SALCAP_TOT_RCC', 'MTOUSO_TARJETA_RCC', 'SALDO_VIGENTE', 'PROM_INC_RCC_ULT60M']),
                        ('_GRP_CI',  ['MTOUSO_TARJETA_RCC', 'TASA_MAXIMA_ACTUAL_ENT', 'SOW_ENT', 'APALANCAMIENTO_RCC'])]:
        grp = all_c.groupby(gcol)
        for vc in vcols:
            gm = grp[vc].transform('mean')
            all_c[f'PG_RAT_{vc}_BY_{gcol}'] = all_c[vc] / (np.abs(gm) + 1.0)
            pg_means[(gcol, vc)] = grp[vc].mean().to_dict()

    full = all_c[all_c['_is_te'] == 0].reset_index(drop=True)
    te_f = all_c[all_c['_is_te'] == 1].reset_index(drop=True)

    X_cat_str = full.copy()
    X_te_str  = te_f.copy()
    for col in CAT_COLS:
        tr_s = full[col].astype(object).fillna('MISSING').astype(str)
        te_s = te_f[col].astype(object).fillna('MISSING').astype(str)
        ctype = pd.CategoricalDtype(categories=sorted(set(tr_s.unique()) | set(te_s.unique())))
        full[col] = tr_s.astype(ctype)
        te_f[col] = te_s.astype(ctype)
        X_cat_str[col] = tr_s
        X_te_str[col]  = te_s
    pg_meta = {'ing_bins': ing_bins, 'pg_means': pg_means}
    return full, te_f, X_cat_str, X_te_str, pg_meta

# ==========================================================
# 2. AUTO-SELECTOR RÁPIDO (60 SEG): 3P vs 3P+LAG1_EXTRA vs 5P FILTRADO
# ==========================================================
print("=== [PASO 0] AUTO-SELECTOR RÁPIDO DE DATASET GANADOR (5-FOLD) ===")
full_3p, te_3p, cat_3p, cate_3p, pg_3p = build_cred_dataset(use_p45=False)
full_5p, te_5p, cat_5p, cate_5p, pg_5p = build_cred_dataset(use_p45=True)

EXCLUDE = {'ID_REGISTRO', 'FECHA', 'TARGET', '_h_grp', '_mes_i', '_antig_sf_orig', '_antig_ent_orig',
           '_is_te', '_ING_BIN', '_CALIF_S', '_GRP_CI'}
lag_extra_names = [f'LAG1_{c}' for c in LAG1_EXTRA]

feats_3p_22 = [c for c in full_3p.columns if c not in EXCLUDE and c not in lag_extra_names]
feats_3p_28 = [c for c in full_3p.columns if c not in EXCLUDE]
feats_5p_24 = [c for c in full_5p.columns if c not in EXCLUDE and c not in lag_extra_names]

y      = full_3p['TARGET'].values
fechas = full_3p['FECHA'].values
groups = full_3p['_h_grp'].values
sw_all = np.where((fechas == '2025-07-31') & (y == 1), 0.58, 1.0)

sgkf5 = StratifiedGroupKFold(n_splits=5)
folds5 = list(sgkf5.split(full_3p, y, groups=groups))
p_quick = {
    'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.04,
    'num_leaves': 31, 'min_child_samples': 80, 'subsample': 0.8, 'subsample_freq': 1,
    'colsample_bytree': 0.55, 'reg_alpha': 2.0, 'reg_lambda': 10.0,
    'n_estimators': 2000, 'random_state': 42, 'n_jobs': -1, 'verbose': -1
}

cands = [
    ("OPT1_3P_150vars", full_3p, te_3p, cat_3p, cate_3p, feats_3p_22, pg_3p),
    ("OPT2_3P_156vars", full_3p, te_3p, cat_3p, cate_3p, feats_3p_28, pg_3p),
    ("OPT3_5P_FILT_152", full_5p, te_5p, cat_5p, cate_5p, feats_5p_24, pg_5p),
]

best_opt, best_sc = None, -1.0
for name, df_tr, df_te, df_cs, df_ces, flist, pg_m in cands:
    oof = np.zeros(len(df_tr))
    for tr_i, va_i in folds5:
        m = lgb.LGBMClassifier(**p_quick)
        m.fit(df_tr.iloc[tr_i][flist], y[tr_i], sample_weight=sw_all[tr_i],
              eval_set=[(df_tr.iloc[va_i][flist], y[va_i])],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        oof[va_i] = m.predict_proba(df_tr.iloc[va_i][flist])[:, 1]
    aucs = {m[5:7]: roc_auc_score(y[fechas == m], oof[fechas == m]) for m in meses}
    pn = np.mean([aucs['05'], aucs['06'], aucs['08']])
    print(f"  {name:<18} ({len(flist):3d} vars) | PromNorm: {pn:.5f} | 05:{aucs['05']:.5f} | 06:{aucs['06']:.5f} | 07:{aucs['07']:.5f} | 08:{aucs['08']:.5f}")
    if pn > best_sc:
        best_sc = pn
        best_opt = (name, df_tr, df_te, df_cs, df_ces, flist, pg_m)

win_name, train_fe, test_fe, X_cat_str_full, X_test_cat_str_full, features, pg_meta = best_opt
print(f"\n>>> GANADOR AUTO-SELECCIONADO PARA CRED: {win_name} ({len(features)} vars, PromNorm={best_sc:.5f})")
print(f"    Match Test 08->09: {test_fe['MATCH_1M'].mean()*100:.2f}%")

X = train_fe[features]
X_test = test_fe[features]
X_cat_str = X_cat_str_full[features]
X_test_cat_str = X_test_cat_str_full[features]
num_features = [c for c in features if c not in CAT_COLS]
cat_categories = {col: list(train_fe[col].cat.categories) for col in CAT_COLS}

def reportar(nombre, oof):
    aucs = {m[5:7]: roc_auc_score(y[fechas == m], oof[fechas == m]) for m in meses}
    prom_n = np.mean([aucs['05'], aucs['06'], aucs['08']])
    glob = roc_auc_score(y, oof)
    print(f">>> {nombre:<20} | PromNorm: {prom_n:.5f} | 05:{aucs['05']:.5f} | 06:{aucs['06']:.5f} | 07:{aucs['07']:.5f} | 08:{aucs['08']:.5f} | Glob:{glob:.5f}")
    return prom_n

def guardar_sub(preds, filename):
    id_col, target_col = sub.columns[0], sub.columns[1]
    out = sub.copy()
    out[target_col] = out[id_col].map(dict(zip(test_fe['ID_REGISTRO'], preds)))
    assert out[target_col].isnull().sum() == 0, f"Nulos en {filename}"
    out.to_csv(filename, index=False, float_format='%.6f')
    print(f"    -> Guardado: {filename} (media={preds.mean():.4f})")

# 10-Fold StratifiedGroupKFold por cliente (cero fuga de información)
N_FOLDS = 10
sgkf10 = StratifiedGroupKFold(n_splits=N_FOLDS)
folds = list(sgkf10.split(X, y, groups=groups))

oofs_cred, preds_cred, models_cred = {}, {}, {}

# ==========================================================
# MODELO CRED-1: LIGHTGBM GBDT (10-FOLD)
# ==========================================================
print("\n=== [1/6] CRED LightGBM GBDT (10-Fold) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
for fold, (tr_i, va_i) in enumerate(folds, 1):
    m = lgb.LGBMClassifier(
        objective='binary', metric='auc', learning_rate=0.025,
        num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.50, reg_alpha=2.5, reg_lambda=12.0,
        n_estimators=4000, random_state=1100 + fold, n_jobs=-1, verbose=-1
    )
    m.fit(X.iloc[tr_i], y[tr_i], sample_weight=sw_all[tr_i],
          eval_set=[(X.iloc[va_i], y[va_i])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
    pred += m.predict_proba(X_test)[:, 1] / N_FOLDS
    fold_models.append(m)
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (iter: {m.best_iteration_})")
reportar("CRED_LGB_GBDT", oof)
oofs_cred['cred_lgb_gbdt'], preds_cred['cred_lgb_gbdt'] = oof, pred
models_cred['cred_lgb_gbdt'] = fold_models
np.save('oof_cred_lgb_gbdt.npy', oof); np.save('pred_cred_lgb_gbdt.npy', pred)

# Guardado inmediato de versión ligera de producción (LGB GBDT 10-Fold + metadata para MVP y SHAP)
joblib.dump({
    'nombre': 'CRED_LGB_PROD',
    'dataset_ganador': win_name,
    'features': features,
    'num_features': num_features,
    'cat_cols': CAT_COLS,
    'cat_categories': cat_categories,
    'pg_meta': pg_meta,
    'models': fold_models,
}, 'modelos/modelo_cred_lgb_prod.joblib', compress=3)
print("    -> Guardado: modelos/modelo_cred_lgb_prod.joblib")

# ==========================================================
# MODELO CRED-2: LIGHTGBM EXTRATREES (10-FOLD)
# ==========================================================
print("\n=== [2/6] CRED LightGBM ExtraTrees (10-Fold) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
for fold, (tr_i, va_i) in enumerate(folds, 1):
    m = lgb.LGBMClassifier(
        objective='binary', metric='auc', extra_trees=True,
        learning_rate=0.025, num_leaves=63, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.50,
        reg_alpha=3.0, reg_lambda=15.0,
        n_estimators=4500, random_state=1200 + fold, n_jobs=-1, verbose=-1
    )
    m.fit(X.iloc[tr_i], y[tr_i], sample_weight=sw_all[tr_i],
          eval_set=[(X.iloc[va_i], y[va_i])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
    pred += m.predict_proba(X_test)[:, 1] / N_FOLDS
    fold_models.append(m)
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (iter: {m.best_iteration_})")
reportar("CRED_LGB_ET", oof)
oofs_cred['cred_lgb_et'], preds_cred['cred_lgb_et'] = oof, pred
models_cred['cred_lgb_et'] = fold_models
np.save('oof_cred_lgb_et.npy', oof); np.save('pred_cred_lgb_et.npy', pred)
joblib.dump(fold_models, 'modelos/cred_lgb_et.joblib', compress=3)

# ==========================================================
# MODELO CRED-3: XGBOOST DEPTHWISE (10-FOLD)
# ==========================================================
print("\n=== [3/6] CRED XGBoost Depthwise (10-Fold) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
for fold, (tr_i, va_i) in enumerate(folds, 1):
    m = xgb.XGBClassifier(
        objective='binary:logistic', eval_metric='auc',
        tree_method='hist', grow_policy='depthwise', enable_categorical=True,
        learning_rate=0.025, max_depth=6, min_child_weight=90,
        subsample=0.8, colsample_bytree=0.50,
        reg_alpha=2.5, reg_lambda=12.0,
        n_estimators=4000, early_stopping_rounds=100,
        random_state=1300 + fold, n_jobs=-1
    )
    m.fit(X.iloc[tr_i], y[tr_i], sample_weight=sw_all[tr_i],
          eval_set=[(X.iloc[va_i], y[va_i])], verbose=False)
    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
    pred += m.predict_proba(X_test)[:, 1] / N_FOLDS
    fold_models.append(m)
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (iter: {m.best_iteration})")
reportar("CRED_XGB_DEPTH", oof)
oofs_cred['cred_xgb_depth'], preds_cred['cred_xgb_depth'] = oof, pred
models_cred['cred_xgb_depth'] = fold_models
np.save('oof_cred_xgb_depth.npy', oof); np.save('pred_cred_xgb_depth.npy', pred)
joblib.dump(fold_models, 'modelos/cred_xgb_depth.joblib', compress=3)

# ==========================================================
# MODELO CRED-4: XGBOOST LOSSGUIDE (10-FOLD)
# ==========================================================
print("\n=== [4/6] CRED XGBoost Lossguide (10-Fold) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
for fold, (tr_i, va_i) in enumerate(folds, 1):
    m = xgb.XGBClassifier(
        objective='binary:logistic', eval_metric='auc',
        tree_method='hist', grow_policy='lossguide', enable_categorical=True,
        learning_rate=0.025, max_depth=0, max_leaves=45, min_child_weight=110,
        subsample=0.8, colsample_bytree=0.45,
        reg_alpha=3.0, reg_lambda=15.0,
        n_estimators=4000, early_stopping_rounds=100,
        random_state=1400 + fold, n_jobs=-1
    )
    m.fit(X.iloc[tr_i], y[tr_i], sample_weight=sw_all[tr_i],
          eval_set=[(X.iloc[va_i], y[va_i])], verbose=False)
    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
    pred += m.predict_proba(X_test)[:, 1] / N_FOLDS
    fold_models.append(m)
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (iter: {m.best_iteration})")
reportar("CRED_XGB_LGUIDE", oof)
oofs_cred['cred_xgb_lguide'], preds_cred['cred_xgb_lguide'] = oof, pred
models_cred['cred_xgb_lguide'] = fold_models
np.save('oof_cred_xgb_lguide.npy', oof); np.save('pred_cred_xgb_lguide.npy', pred)
joblib.dump(fold_models, 'modelos/cred_xgb_lguide.joblib', compress=3)

# ==========================================================
# MODELO CRED-5: CATBOOST SYMMETRIC DEPTH=7 (10-FOLD)
# ==========================================================
print("\n=== [5/6] CRED CatBoost Symmetric Depth=7 (10-Fold) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
test_pool = Pool(X_test_cat_str, cat_features=CAT_COLS)
for fold, (tr_i, va_i) in enumerate(folds, 1):
    tr_pool = Pool(X_cat_str.iloc[tr_i], y[tr_i], cat_features=CAT_COLS, weight=sw_all[tr_i])
    va_pool = Pool(X_cat_str.iloc[va_i], y[va_i], cat_features=CAT_COLS)
    m = CatBoostClassifier(
        iterations=4000, learning_rate=0.038, depth=7, l2_leaf_reg=12.0,
        random_strength=1.2, eval_metric='AUC', random_seed=1500 + fold,
        thread_count=-1, early_stopping_rounds=90, verbose=False
    )
    m.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    oof[va_i] = m.predict_proba(va_pool)[:, 1]
    pred += m.predict_proba(test_pool)[:, 1] / N_FOLDS
    fold_models.append(m)
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (iter: {m.get_best_iteration()})")
reportar("CRED_CATBOOST_D7", oof)
oofs_cred['cred_catboost'], preds_cred['cred_catboost'] = oof, pred
models_cred['cred_catboost'] = fold_models
np.save('oof_cred_catboost.npy', oof); np.save('pred_cred_catboost.npy', pred)
joblib.dump(fold_models, 'modelos/cred_catboost.joblib', compress=3)

# ==========================================================
# MODELO CRED-6: RED NEURONAL TABULAR MLP v2 (CON BANDERAS DE NULOS)
# ==========================================================
print("\n=== [6/6] CRED Red Neuronal MLP v2 (10-Fold, Missing Indicators) ===")
oof, pred = np.zeros(len(X)), np.zeros(len(X_test))
fold_models = []
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_cat_oh = ohe.fit_transform(X_cat_str[CAT_COLS]).astype(np.float32)
X_te_cat_oh = ohe.transform(X_test_cat_str[CAT_COLS]).astype(np.float32)

X_num_raw = train_fe[num_features].to_numpy(dtype=np.float32)
X_te_num_raw = test_fe[num_features].to_numpy(dtype=np.float32)

# Banderas binarias para columnas con >1% de nulos (señal bancaria crítica para NN)
nan_rate = np.isnan(X_num_raw).mean(axis=0)
nan_cols_idx = np.where((nan_rate > 0.01) & (nan_rate < 0.99))[0]
X_nan_tr = np.isnan(X_num_raw[:, nan_cols_idx]).astype(np.float32)
X_nan_te = np.isnan(X_te_num_raw[:, nan_cols_idx]).astype(np.float32)

for fold, (tr_i, va_i) in enumerate(folds, 1):
    rng = np.random.RandomState(1600 + fold)
    jul_pos = (fechas[tr_i] == '2025-07-31') & (y[tr_i] == 1)
    tr_sub = tr_i[(~jul_pos) | (rng.rand(len(tr_i)) < 0.58)]

    imp = SimpleImputer(strategy='median')
    qt  = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=100000, random_state=1600 + fold)

    X_tr_n = np.clip(qt.fit_transform(imp.fit_transform(X_num_raw[tr_sub])), -5.0, 5.0).astype(np.float32)
    X_va_n = np.clip(qt.transform(imp.transform(X_num_raw[va_i])), -5.0, 5.0).astype(np.float32)
    X_te_n = np.clip(qt.transform(imp.transform(X_te_num_raw)), -5.0, 5.0).astype(np.float32)

    X_tr_mlp = np.hstack([X_tr_n, X_nan_tr[tr_sub], X_cat_oh[tr_sub]])
    X_va_mlp = np.hstack([X_va_n, X_nan_tr[va_i],   X_cat_oh[va_i]])
    X_te_mlp = np.hstack([X_te_n, X_nan_te,         X_te_cat_oh])

    mlp = MLPClassifier(
        hidden_layer_sizes=(384, 192, 64), activation='relu', alpha=0.08,
        batch_size=1024, learning_rate_init=1e-3, max_iter=35,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
        random_state=1600 + fold
    )
    mlp.fit(X_tr_mlp, y[tr_sub])
    oof[va_i] = mlp.predict_proba(X_va_mlp)[:, 1]
    pred += mlp.predict_proba(X_te_mlp)[:, 1] / N_FOLDS
    fold_models.append({'mlp': mlp, 'imp': imp, 'qt': qt})
    print(f"  Fold {fold:2d}: {roc_auc_score(y[va_i], oof[va_i]):.5f} (epochs: {mlp.n_iter_})")
reportar("CRED_MLP_V2", oof)
oofs_cred['cred_mlp'], preds_cred['cred_mlp'] = oof, pred
models_cred['cred_mlp'] = fold_models
np.save('oof_cred_mlp.npy', oof); np.save('pred_cred_mlp.npy', pred)
joblib.dump({'folds': fold_models, 'ohe': ohe, 'nan_cols_idx': nan_cols_idx}, 'modelos/cred_mlp.joblib', compress=3)

# ==========================================================
# 7. ENSEMBLE CRED Y GUARDADO FINAL CON JOBLIB
# ==========================================================
m05, m06, m08 = (fechas == '2025-05-31'), (fechas == '2025-06-30'), (fechas == '2025-08-31')
def score_prom_norm(vec):
    return (roc_auc_score(y[m05], vec[m05]) + roc_auc_score(y[m06], vec[m06]) + roc_auc_score(y[m08], vec[m08])) / 3.0

def optimizar_pesos(mat):
    w = np.ones(mat.shape[1]) / mat.shape[1]
    best = score_prom_norm(mat @ w)
    for step in [0.15, 0.08, 0.04, 0.02, 0.01, 0.005]:
        improved = True
        while improved:
            improved = False
            for i in range(len(w)):
                for delta in (step, -step):
                    cand = w.copy()
                    cand[i] = max(0.0, cand[i] + delta)
                    if cand.sum() == 0:
                        continue
                    cand /= cand.sum()
                    sc = score_prom_norm(mat @ cand)
                    if sc > best + 1e-7:
                        best, w, improved = sc, cand, True
    return w, best

# CRED (6 arquitecturas)
print("\n=== [A] MOTOR CRED - ENSEMBLE FINAL (6 ARQUITECTURAS, Optimizing PromNorm AUC) ===")
cred_names = list(oofs_cred.keys())
OOF_CRED  = np.column_stack([oofs_cred[k] for k in cred_names])
PRED_CRED = np.column_stack([preds_cred[k] for k in cred_names])
w_cred, _ = optimizar_pesos(OOF_CRED)
print("Pesos CRED:", dict(zip(cred_names, np.round(w_cred, 4))))
reportar("CRED_SUPER_PROB", OOF_CRED @ w_cred)
guardar_sub(PRED_CRED @ w_cred, 'sub19_cred_super_prob.csv')

# Empaquetado completo del ensamble CRED (solo arquitecturas con peso > 0 + metadata)
modelos_activos = {k: models_cred[k] for k, w in zip(cred_names, w_cred) if w > 0}
artefacto_cred = {
    'nombre': 'CRED_SUPER_ENSEMBLE',
    'dataset_ganador': win_name,
    'features': features,
    'num_features': num_features,
    'cat_cols': CAT_COLS,
    'cat_categories': cat_categories,
    'pg_meta': pg_meta,
    'cred_names': cred_names,
    'weights': w_cred,
    'weights_dict': dict(zip(cred_names, w_cred.tolist())),
    'models': modelos_activos,
    'mlp_preproc': {'ohe': ohe, 'nan_cols_idx': nan_cols_idx},
}
joblib.dump(artefacto_cred, 'modelos/modelo_cred_completo.joblib', compress=3)
print("    -> Guardado artefacto completo: modelos/modelo_cred_completo.joblib")
print("\n ¡Modelo CRED finalizado!")