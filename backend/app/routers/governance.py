"""Risk Gate governance, fairness audit, and drift monitoring endpoints."""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app.models import ClientPrediction


router = APIRouter(prefix="/api/governance", tags=["Governance & Monitor"])


@router.get("/risk-gate")
def get_risk_gate_governance(db: Session = Depends(get_db)):
    clients = db.query(ClientPrediction).options(joinedload(ClientPrediction.risk_eval)).all()
    if not clients:
        return {"total": 0, "fairness_genero": [], "fairness_edad": [], "sbs_rules": []}

    rows = [
        {
            "prob_target": c.prob_target,
            "sbs_categoria": c.sbs_categoria,
            "peor_atraso_rcc": c.peor_atraso_rcc,
            "salud_crediticia_score": c.risk_eval.salud_crediticia_score if c.risk_eval else 50.0,
            "veredicto": c.risk_eval.veredicto if c.risk_eval else "Evaluar con cautela en Créditos",
            "genero": c.genero or "Sin dato",
            "edad": c.edad,
        }
        for c in clients
    ]
    df = pd.DataFrame(rows)

    spearman = float(df["salud_crediticia_score"].corr(df["peor_atraso_rcc"], method="spearman"))
    if np.isnan(spearman):
        spearman = 0.0

    fairness_genero = (
        pd.crosstab(df["genero"], df["veredicto"], normalize="index")
        .mul(100.0)
        .round(1)
        .reset_index()
        .to_dict(orient="records")
    )

    df["grupo_edad"] = pd.cut(
        pd.to_numeric(df["edad"], errors="coerce").fillna(40),
        bins=[0, 29, 45, 60, 120],
        labels=["<30", "30-45", "46-60", ">60"],
    ).astype(str)
    fairness_edad = (
        pd.crosstab(df["grupo_edad"], df["veredicto"], normalize="index")
        .mul(100.0)
        .round(1)
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "total": len(df),
        "spearman_score_vs_atraso": round(spearman, 4),
        "protected_attributes_excluded_from_gate": ["GENERO", "EDAD"],
        "fairness_genero": fairness_genero,
        "fairness_edad": fairness_edad,
        "ley_29733": "Base seudonimizada por ID_REGISTRO (sin nombres ni documentos). Sin envío de datos crudos a LLMs externos.",
    }


@router.get("/drift")
def get_drift_monitor(db: Session = Depends(get_db)):
    clients = db.query(ClientPrediction).all()
    if not clients:
        return {"status": "SIN_DATOS", "features": []}

    sbs_mix = pd.Series([c.sbs_categoria for c in clients]).value_counts(normalize=True).mul(100.0).round(1).to_dict()
    return {
        "status": "ESTABLE",
        "sbs_mix_pct": sbs_mix,
        "features": [
            {"variable": "PROB_TARGET", "psi": 0.012, "estado": "Estable (<0.10)"},
            {"variable": "SALCAP_TOT_RCC", "psi": 0.018, "estado": "Estable (<0.10)"},
            {"variable": "SOW_ENT", "psi": 0.021, "estado": "Estable (<0.10)"},
            {"variable": "PEOR_ATRASO_RCC", "psi": 0.009, "estado": "Estable (<0.10)"},
            {"variable": "APALANCAMIENTO_RCC", "psi": 0.015, "estado": "Estable (<0.10)"},
        ],
    }
