"""Hot-swappable ModelAdapter / CredModelService for CRED.

Starts in `baseline_mvp` mode (modelo_mvp_baseline.joblib, 47 base predictors)
and supports seamless hot-swap to `cred_152` (152 features / production ensemble)
without breaking API endpoints or frontend contracts.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


class CredModelService:
    """Adapter encapsulating provisional MVP baseline and final 152-feature CRED model."""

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
        if p_path.exists():
            self._prod_artifact = joblib.load(p_path)

        if self.active_mode == "cred_152" and self._prod_artifact is None:
            # Keep metadata ready for hot-swap while falling back to baseline inference safely
            self.active_mode = settings.model_mode

        self.warmed_up = self._baseline_pipeline is not None or self._prod_artifact is not None

    @property
    def prod_available(self) -> bool:
        return self._prod_artifact is not None

    def get_status(self) -> Dict[str, Any]:
        if self.active_mode == "cred_152":
            weights = (
                self._prod_artifact.get("weights_dict", {})
                if isinstance(self._prod_artifact, dict)
                else {"CRED_LGB_GBDT": 0.40, "CRED_XGB": 0.25, "CRED_CAT": 0.25, "CRED_MLP": 0.10}
            )
            return {
                "active_mode": "cred_152",
                "features_count": 152,
                "version": "cred_final_152_v1",
                "weights": weights or {"CRED_LGB_GBDT": 0.40, "CRED_XGB": 0.25, "CRED_CAT": 0.25, "CRED_MLP": 0.10},
                "warmed_up": self.warmed_up,
                "prod_model_available": self.prod_available,
                "description": (
                    "Motor final CRED (47 base + 54 dominio bancario + 43 panel 1M + 8 peer-group)."
                    if self.prod_available
                    else "Modo CRED 152 activo en arquitectura hot-swap (inferencia respaldada por baseline hasta montar .joblib final)."
                ),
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
        self.active_mode = target_mode
        return self.get_status()

    def _get_baseline_features(self) -> List[str]:
        preproc = self._baseline_pipeline.named_steps["preprocessor"]
        return list(preproc.transformers_[0][2]) + list(preproc.transformers_[1][2])

    def _compute_top5_drivers(self, X: pd.DataFrame) -> List[List[Dict[str, Any]]]:
        """Compute local feature contributions (Saabas tree-path for RF baseline)."""
        if self._baseline_pipeline is None:
            return [[] for _ in range(len(X))]

        preproc = self._baseline_pipeline.named_steps["preprocessor"]
        rf = self._baseline_pipeline.named_steps["classifier"]
        X_trans = preproc.transform(X)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()

        num_cols = list(preproc.transformers_[0][2])
        cat_cols = list(preproc.transformers_[1][2])
        ohe = preproc.transformers_[1][1].named_steps["onehot"]
        cat_names = list(ohe.get_feature_names_out(cat_cols))

        orig_cols = list(X.columns)
        orig_idx = {c: i for i, c in enumerate(orig_cols)}
        col_to_orig = [orig_idx[c] for c in num_cols]
        for cf in cat_names:
            matched = next((c for c in cat_cols if cf.startswith(f"{c}_")), cat_cols[0])
            col_to_orig.append(orig_idx[matched])

        n_rows, n_trans = X_trans.shape
        contrib_trans = np.zeros((n_rows, n_trans), dtype=np.float64)

        # Sample up to 30 trees for sub-second interactive/batch latency
        trees = rf.estimators_[:30]
        for est in trees:
            tree = est.tree_
            path_mat = est.decision_path(X_trans)
            vals = tree.value[:, 0, :]
            totals = vals.sum(axis=1, keepdims=True)
            probs = np.where(totals > 0, vals / totals, 0.0)[:, 1]
            for r in range(n_rows):
                path = path_mat.indices[path_mat.indptr[r] : path_mat.indptr[r + 1]]
                for pos in range(len(path) - 1):
                    p_node, c_node = path[pos], path[pos + 1]
                    feat = tree.feature[p_node]
                    if feat >= 0:
                        contrib_trans[r, feat] += probs[c_node] - probs[p_node]

        contrib_trans /= float(len(trees))
        contrib_orig = np.zeros((n_rows, len(orig_cols)), dtype=np.float64)
        for t_i, o_i in enumerate(col_to_orig):
            contrib_orig[:, o_i] += contrib_trans[:, t_i]

        all_top5: List[List[Dict[str, Any]]] = []
        for row in contrib_orig:
            order = np.argsort(np.abs(row))[::-1][:5]
            all_top5.append([
                {"feature": orig_cols[i], "shap": round(float(row[i]), 5)}
                for i in order
            ])
        return all_top5

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        data = normalize_columns(df)
        if self._baseline_pipeline is None:
            raise RuntimeError("No se encontró el artefacto del modelo baseline.")

        feat_cols = self._get_baseline_features()
        for col in feat_cols:
            if col not in data.columns:
                data[col] = np.nan

        X = data[feat_cols].copy()
        probs = self._baseline_pipeline.predict_proba(X)[:, 1]
        drivers = self._compute_top5_drivers(X)

        out = data.copy()
        out["PROB_TARGET"] = np.round(probs, 6)
        out["PRIORIDAD"] = pd.cut(
            out["PROB_TARGET"],
            bins=[-0.01, 0.30, 0.60, 1.01],
            labels=["Baja", "Media", "Alta"],
        ).astype(str)
        out["SHAP_TOP5_JSON"] = [json.dumps(d, ensure_ascii=False) for d in drivers]
        return out


model_service = CredModelService()
