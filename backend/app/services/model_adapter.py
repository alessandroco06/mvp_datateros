"""Hot-swappable ModelAdapter / CredModelService for CRED.

Supports:
- `cred_152`: Official CRED_SUPER_ENSEMBLE (OPT3_5P_FILT_152, 152 features) backed by
  LightGBM GBDT + ExtraTrees (10 folds each) and exact LightGBM pred_contrib=True SHAP.
- `baseline_mvp`: Provisional baseline (modelo_mvp_baseline.joblib, 47 base predictors).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from app.config import settings


COLUMN_ALIASES = {
    "ANTIGÜEDAD_SF": "ANTIGUEDAD_SF",
    "ANTIGÃœEDAD_SF": "ANTIGUEDAD_SF",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    new_cols = []
    for col in data.columns:
        c = COLUMN_ALIASES.get(str(col).strip(), str(col).strip())
        c = "".join(
            ch for ch in unicodedata.normalize("NFKD", c)
            if not unicodedata.combining(ch)
        )
        new_cols.append(c)
    data.columns = new_cols
    if "NIVEL_EDUCATIVO" in data.columns:
        data["NIVEL_EDUCATIVO"] = data["NIVEL_EDUCATIVO"].replace({"TÃ©cnica": "Técnica"})
    return data


def _patch_sklearn_compat(pipeline: Any) -> None:
    """Ensure SimpleImputer pickled in sklearn 1.4.0 runs cleanly on sklearn 1.9.0."""
    if not hasattr(pipeline, "named_steps"):
        return
    preproc = pipeline.named_steps.get("preprocessor")
    if preproc is None or not hasattr(preproc, "transformers_"):
        return
    for _, trans, _ in preproc.transformers_:
        if hasattr(trans, "named_steps"):
            for step in trans.named_steps.values():
                if hasattr(step, "_fit_dtype") and not hasattr(step, "_fill_dtype"):
                    step._fill_dtype = step._fit_dtype


def _build_cred_152_features(df: pd.DataFrame, art: Dict[str, Any]) -> pd.DataFrame:
    """Reproduce OPT3_5P_FILT_152 feature engineering for single-cut or batch inference."""
    d = df.copy()
    eps = 1e-5

    # Ensure base numeric columns exist
    base_num_defaults = [
        "MESES_PENDIENTES_MAX", "AVANCE_MONTO_MAX", "NRO_CUO_PAG_MIN", "MESES_VIG_CREORI_MIN",
        "AVANCE_CUO_TOT", "ANTIGUEDAD_PRIMER_DESEM_ENT", "NRO_MESES_ACTIVO_ENT_ULT60M",
        "ANTIGUEDAD_SF", "MONTO_DESEMBOLSADO_ENT", "TASA_MIN_ENT", "PLAZO_PROM_MESES_ENT",
        "TASA_MAX_ENT", "SALDO_STDDEV_ENT_ULT6M", "SALDO_STDDEV_ENT_ULT12M",
        "SALDO_STDDEV_ENT_ULT24M", "SALDO_STDDEV_ENT_ULT60M", "SALDO_COEF_VAR_ENT_ULT6M",
        "SALDO_COEF_VAR_ENT_ULT12M", "SALDO_COEF_VAR_ENT_ULT24M", "SALDO_COEF_VAR_ENT_ULTTOTAL",
        "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL", "NRO_DESEMBOLSOS_ENT_ULT60M",
        "NRO_PRODUCTOS_ENT_ULTTOTAL", "NRO_CREDITOS_ACTUAL_ENT", "PLAZO_MESES_MIN_ORI",
        "SALDO_VIGENTE", "TASA_MAXIMA_ACTUAL_ENT", "NROENT_USO_TARJ_RCC", "NROENT_TOT_RCC",
        "SOW_ENT", "SALCAP_TOT_RCC", "NROENT_DIR_CONSUMO_RCC_3M", "MTOUSO_TARJETA_RCC",
        "RATIOSALDO_RCC_3M", "PEOR_ATRASO_RCC", "SALDO_CMAC_ENTRE_SALDOTOT",
        "SALDO_CMAC_ENTRE_SALDOTOT_3M", "PROM_INC_RCC_ULT60M", "INGRESO", "EDAD",
        "SALDO_CONVENIO_PROM_RCC_ULT12M", "SALDO_CONSUMO_PROM_RCC_ULT3M",
    ]
    for col in base_num_defaults:
        if col not in d.columns:
            d[col] = np.nan
        d[col] = pd.to_numeric(d[col], errors="coerce")

    d["flag_nulo_hist_ent"] = d["MONTO_DESEMBOLSADO_ENT"].isnull().astype(int)
    for m in ["6M", "12M", "24M"]:
        std_col, cv_col = f"SALDO_STDDEV_ENT_ULT{m}", f"SALDO_COEF_VAR_ENT_ULT{m}"
        d[f"SALDO_PROM_EST_{m}"] = np.where(d[cv_col] > eps, d[std_col] / d[cv_col], np.nan)

    d["RATIO_SALDO_ACTUAL_VS_6M"] = d["SALDO_VIGENTE"] / (d["SALDO_PROM_EST_6M"] + 1)
    d["RATIO_SALDO_6M_VS_12M"] = d["SALDO_PROM_EST_6M"] / (d["SALDO_PROM_EST_12M"] + 1)
    d["RATIO_SALDO_12M_VS_24M"] = d["SALDO_PROM_EST_12M"] / (d["SALDO_PROM_EST_24M"] + 1)
    d["AMORTIZACION_ULT6M"] = d["SALDO_PROM_EST_6M"] - d["SALDO_VIGENTE"]
    d["PCT_AMORTIZACION_6M"] = d["AMORTIZACION_ULT6M"] / (d["SALDO_PROM_EST_6M"] + 1)
    d["PCT_CUOTAS_PAGADAS"] = d["NRO_CUO_PAG_MIN"] / (d["PLAZO_MESES_MIN_ORI"] + 1)
    d["PCT_MESES_PENDIENTES"] = d["MESES_PENDIENTES_MAX"] / (d["PLAZO_MESES_MIN_ORI"] + 1)
    d["RATIO_SALDO_VS_DESEMBOLSO"] = d["SALDO_VIGENTE"] / (d["MONTO_DESEMBOLSADO_ENT"] + 1)
    d["SALDO_POR_CREDITO_ACTUAL"] = d["SALDO_VIGENTE"] / (d["NRO_CREDITOS_ACTUAL_ENT"] + 1)
    d["SALDO_VS_TICKET_PROM"] = d["SALDO_VIGENTE"] / (d["TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"] + 1)
    d["DEUDA_COMPETENCIA"] = (d["SALCAP_TOT_RCC"] - d["SALDO_VIGENTE"]).clip(lower=0)
    d["APALANCAMIENTO_RCC"] = d["SALCAP_TOT_RCC"] / (d["INGRESO"] + 1)
    d["APALANCAMIENTO_ENT"] = d["SALDO_VIGENTE"] / (d["INGRESO"] + 1)
    d["USO_TC_VS_INGRESO"] = d["MTOUSO_TARJETA_RCC"] / (d["INGRESO"] + 1)
    d["SHARE_CONSUMO_RCC"] = d["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (d["SALCAP_TOT_RCC"] + 1)
    d["SHARE_CONVENIO_RCC"] = d["SALDO_CONVENIO_PROM_RCC_ULT12M"] / (d["SALCAP_TOT_RCC"] + 1)
    d["SOW_CALCULADO"] = d["SALDO_VIGENTE"] / (d["SALCAP_TOT_RCC"] + 1)
    d["DIFF_SOW"] = d["SOW_ENT"] - d["SOW_CALCULADO"]
    d["VAR_SHARE_CMAC_3M"] = d["SALDO_CMAC_ENTRE_SALDOTOT"] - d["SALDO_CMAC_ENTRE_SALDOTOT_3M"]
    d["FRECUENCIA_DESEMBOLSOS"] = d["NRO_DESEMBOLSOS_ENT_ULT60M"] / (d["NRO_MESES_ACTIVO_ENT_ULT60M"] + 1)
    d["FIDELIDAD_ENT_VS_SF"] = d["ANTIGUEDAD_PRIMER_DESEM_ENT"] / (d["ANTIGUEDAD_SF"] + 1)
    d["RANGO_TASA_ENT"] = d["TASA_MAX_ENT"] - d["TASA_MIN_ENT"]
    d["RATIO_TASA_ACTUAL_VS_MAX"] = d["TASA_MAXIMA_ACTUAL_ENT"] / (d["TASA_MAX_ENT"] + eps)
    d["PCT_ENTIDADES_CON_TC"] = d["NROENT_USO_TARJ_RCC"] / (d["NROENT_TOT_RCC"] + 1)
    d["TIENE_USO_TC"] = (d["MTOUSO_TARJETA_RCC"] > 0).astype(int)
    d["MTO_TC_POR_ENTIDAD"] = d["MTOUSO_TARJETA_RCC"] / (d["NROENT_USO_TARJ_RCC"] + 1)
    d["SHARE_TC_EN_RCC"] = d["MTOUSO_TARJETA_RCC"] / (d["SALCAP_TOT_RCC"] + 1)
    d["SHARE_TC_EN_CONSUMO"] = d["MTOUSO_TARJETA_RCC"] / (d["SALDO_CONSUMO_PROM_RCC_ULT3M"] + 1)
    d["CONSUMO_POR_ENT_3M"] = d["SALDO_CONSUMO_PROM_RCC_ULT3M"] / (d["NROENT_DIR_CONSUMO_RCC_3M"] + 1)
    d["SALDO_POR_ENT_RCC"] = d["SALCAP_TOT_RCC"] / (d["NROENT_TOT_RCC"] + 1)
    d["RATIO_ENT_CONSUMO_VS_TOT"] = d["NROENT_DIR_CONSUMO_RCC_3M"] / (d["NROENT_TOT_RCC"] + 1)
    d["PROM_INC_VS_INGRESO"] = d["PROM_INC_RCC_ULT60M"] / (d["INGRESO"] + 1)
    d["PROM_INC_VS_SALCAP"] = d["PROM_INC_RCC_ULT60M"] / (d["SALCAP_TOT_RCC"] + 1)
    d["INTER_TC_X_ENT_CONSUMO"] = d["MTOUSO_TARJETA_RCC"] * d["NROENT_DIR_CONSUMO_RCC_3M"]
    d["DEUDA_COMP_VS_INGRESO"] = d["DEUDA_COMPETENCIA"] / (d["INGRESO"] + 1)
    d["INTER_RATIOSALDO_X_TC"] = d["RATIOSALDO_RCC_3M"] * d["MTOUSO_TARJETA_RCC"]
    d["INTER_RATIOSALDO_X_CONSUMO"] = d["RATIOSALDO_RCC_3M"] * d["NROENT_DIR_CONSUMO_RCC_3M"]
    d["CREC_RCC_VS_ENT"] = d["RATIOSALDO_RCC_3M"] - d["RATIO_SALDO_ACTUAL_VS_6M"]
    d["RATIOSALDO_VS_SOW"] = d["RATIOSALDO_RCC_3M"] / (d["SOW_ENT"] + eps)
    d["PCT_VIDA_TRANSCURRIDA"] = d["MESES_VIG_CREORI_MIN"] / (d["PLAZO_MESES_MIN_ORI"] + 1)
    d["MESES_RESTANTES_CREORI"] = (d["PLAZO_MESES_MIN_ORI"] - d["MESES_VIG_CREORI_MIN"]).clip(lower=0)
    d["RATIO_PLAZO_MIN_VS_PROM"] = d["PLAZO_MESES_MIN_ORI"] / (d["PLAZO_PROM_MESES_ENT"] + 1)
    d["DIFF_PLAZO_PROM_VS_MIN"] = d["PLAZO_PROM_MESES_ENT"] - d["PLAZO_MESES_MIN_ORI"]
    d["RATIO_TASA_ACTUAL_VS_MIN"] = d["TASA_MAXIMA_ACTUAL_ENT"] / (d["TASA_MIN_ENT"] + eps)
    d["POSICION_TASA_ACTUAL"] = (d["TASA_MAXIMA_ACTUAL_ENT"] - d["TASA_MIN_ENT"]) / (d["RANGO_TASA_ENT"] + eps)
    d["RATIO_ANTIGUEDAD_EDAD"] = d["ANTIGUEDAD_SF"] / (d["EDAD"] + 1)
    d["INGRESO_POR_EDAD"] = d["INGRESO"] / (d["EDAD"] + 1)
    d["INGRESO_POR_ANTIG_SF"] = d["INGRESO"] / (d["ANTIGUEDAD_SF"] + 1)
    d["RATIO_CV_6M_VS_TOTAL"] = d["SALDO_COEF_VAR_ENT_ULT6M"] / (d["SALDO_COEF_VAR_ENT_ULTTOTAL"] + eps)
    d["RATIO_AVANCE_CUO_MONTO"] = d["AVANCE_CUO_TOT"] / (d["AVANCE_MONTO_MAX"] + eps)

    # Peer-Group features using pg_meta from the official artifact
    pg_meta = art.get("pg_meta", {})
    ing_bins = pg_meta.get("ing_bins")
    pg_means = pg_meta.get("pg_means", {})
    if ing_bins is not None and len(ing_bins) > 1:
        bins_fixed = np.array(ing_bins, dtype=float)
        bins_fixed[0] = -np.inf
        bins_fixed[-1] = np.inf
        ing_q = pd.cut(d["INGRESO"], bins=bins_fixed, labels=False)
        d["_ING_BIN"] = ing_q.fillna(-1).astype(int).astype(str)
    else:
        d["_ING_BIN"] = "0"

    d["_CALIF_S"] = d.get("PEOR_CALIFICACION_RCC_ULT12M", pd.Series("NA", index=d.index)).astype(object).fillna("NA").astype(str)
    d["_GRP_CI"] = d["_CALIF_S"] + "_" + d["_ING_BIN"]

    for gcol, vcols in [
        ("_ING_BIN", ["SALCAP_TOT_RCC", "MTOUSO_TARJETA_RCC", "SALDO_VIGENTE", "PROM_INC_RCC_ULT60M"]),
        ("_GRP_CI", ["MTOUSO_TARJETA_RCC", "TASA_MAXIMA_ACTUAL_ENT", "SOW_ENT", "APALANCAMIENTO_RCC"]),
    ]:
        for vc in vcols:
            means_dict = pg_means.get((gcol, vc), {})
            gm = d[gcol].map(means_dict).astype(float)
            d[f"PG_RAT_{vc}_BY_{gcol}"] = d[vc] / (np.abs(gm) + 1.0)

    # Ensure all 152 features exist (1M panel features are NaN on single-cut inference, handled natively by LightGBM)
    features: List[str] = art["features"]
    for f in features:
        if f not in d.columns:
            d[f] = np.nan

    # Categorical columns aligned to exact training categories
    cat_categories: Dict[str, List[str]] = art.get("cat_categories", {})
    for col in art.get("cat_cols", []):
        cats = cat_categories.get(col, [])
        s = d[col].astype(object).fillna("MISSING").astype(str)
        if cats:
            s = s.where(s.isin(cats), "MISSING" if "MISSING" in cats else cats[0])
            d[col] = pd.Categorical(s, categories=cats)
        else:
            d[col] = s.astype("category")

    X = d[features].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    return X


class CredModelService:
    """Adapter encapsulating official CRED_152 LightGBM ensemble and provisional baseline."""

    def __init__(self) -> None:
        self.active_mode: str = settings.model_mode
        self.warmed_up: bool = False
        self._baseline_pipeline: Any = None
        self._prod_artifact: Any = None
        self.load_models()

    def load_models(self) -> None:
        b_path = Path(settings.baseline_model_path)
        if b_path.exists():
            self._baseline_pipeline = joblib.load(b_path)
            _patch_sklearn_compat(self._baseline_pipeline)

        p_path = Path(settings.prod_model_path)
        light_prod = settings.prod_model_path
        cred_lgb_candidate = Path(__file__).resolve().parent.parent.parent.parent / "modelos" / "cred_lgb_prod.joblib"
        if cred_lgb_candidate.exists():
            p_path = cred_lgb_candidate
        if p_path.exists():
            self._prod_artifact = joblib.load(p_path)

        if self.active_mode == "cred_152" and self._prod_artifact is None and self._baseline_pipeline is not None:
            self.active_mode = "baseline_mvp"

        self.warmed_up = self._prod_artifact is not None or self._baseline_pipeline is not None

    @property
    def prod_available(self) -> bool:
        return self._prod_artifact is not None

    def get_status(self) -> Dict[str, Any]:
        if self.active_mode == "cred_152" and self._prod_artifact is not None:
            w = self._prod_artifact.get("weights_dict", {})
            return {
                "active_mode": "cred_152",
                "features_count": len(self._prod_artifact.get("features", [])) or 152,
                "version": f"{self._prod_artifact.get('nombre', 'CRED_SUPER_ENSEMBLE')} ({self._prod_artifact.get('dataset_ganador', 'OPT3_5P_FILT_152')})",
                "weights": {str(k): round(float(v), 4) for k, v in w.items()},
                "warmed_up": self.warmed_up,
                "prod_model_available": True,
                "description": "Modelo oficial CRED (152 variables: 47 base + 54 dominio + 43 panel 1M + 8 peer-group) · LightGBM GBDT + ExtraTrees (20 folds).",
            }
        return {
            "active_mode": "baseline_mvp",
            "features_count": 47,
            "version": "modelo_mvp_baseline_v2",
            "weights": {"RandomForestClassifier": 1.0},
            "warmed_up": self.warmed_up,
            "prod_model_available": self.prod_available,
            "description": "Modelo provisional baseline (47 predictores base, estructura intercambiable).",
        }

    def swap_mode(self, target_mode: str) -> Dict[str, Any]:
        if target_mode not in {"baseline_mvp", "cred_152"}:
            raise ValueError("target_mode debe ser 'baseline_mvp' o 'cred_152'")
        if target_mode == "cred_152" and self._prod_artifact is None:
            raise ValueError("No se encontró el artefacto oficial cred_lgb_prod.joblib.")
        self.active_mode = target_mode
        return self.get_status()

    def _predict_cred_152(self, data: pd.DataFrame) -> pd.DataFrame:
        art = self._prod_artifact
        X = _build_cred_152_features(data, art)
        models = art["models"]
        weights = art.get("weights_dict", {})

        w_gbdt = float(weights.get("cred_lgb_gbdt", 0.5))
        w_et = float(weights.get("cred_lgb_et", 0.5))
        w_sum = max(w_gbdt + w_et, 1e-9)

        preds_gbdt = np.mean([m.predict_proba(X)[:, 1] for m in models["cred_lgb_gbdt"]], axis=0)
        if "cred_lgb_et" in models and models["cred_lgb_et"]:
            preds_et = np.mean([m.predict_proba(X)[:, 1] for m in models["cred_lgb_et"]], axis=0)
            probs = (w_gbdt * preds_gbdt + w_et * preds_et) / w_sum
        else:
            probs = preds_gbdt

        # Exact LightGBM SHAP contributions from fold 0 of cred_lgb_gbdt
        feat_names = list(X.columns)
        contrib_full = models["cred_lgb_gbdt"][0].booster_.predict(X, pred_contrib=True)
        contrib = contrib_full[:, :-1]

        top5_list = []
        for row in contrib:
            order = np.argsort(np.abs(row))[::-1][:5]
            top5_list.append([
                {"feature": feat_names[i], "shap": round(float(row[i]), 5)}
                for i in order
            ])

        out = data.copy()
        out["PROB_TARGET"] = np.round(probs, 6)
        out["PRIORIDAD"] = pd.cut(
            out["PROB_TARGET"],
            bins=[-0.01, 0.30, 0.60, 1.01],
            labels=["Baja", "Media", "Alta"],
        ).astype(str)
        out["SHAP_TOP5_JSON"] = [json.dumps(t, ensure_ascii=False) for t in top5_list]
        return out

    def _predict_baseline(self, data: pd.DataFrame) -> pd.DataFrame:
        preproc = self._baseline_pipeline.named_steps["preprocessor"]
        feat_cols = list(preproc.transformers_[0][2]) + list(preproc.transformers_[1][2])
        for col in feat_cols:
            if col not in data.columns:
                data[col] = np.nan
        X = data[feat_cols].copy()
        probs = self._baseline_pipeline.predict_proba(X)[:, 1]

        out = data.copy()
        out["PROB_TARGET"] = np.round(probs, 6)
        out["PRIORIDAD"] = pd.cut(
            out["PROB_TARGET"],
            bins=[-0.01, 0.30, 0.60, 1.01],
            labels=["Baja", "Media", "Alta"],
        ).astype(str)
        out["SHAP_TOP5_JSON"] = "[]"
        return out

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        data = normalize_columns(df)
        if self.active_mode == "cred_152" and self._prod_artifact is not None:
            return self._predict_cred_152(data)
        if self._baseline_pipeline is not None:
            return self._predict_baseline(data)
        raise RuntimeError("No hay ningún modelo cargado.")


model_service = CredModelService()
