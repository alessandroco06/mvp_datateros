"""Single-client and batch CSV scoring endpoints."""
from __future__ import annotations

import io
import json
from typing import List

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.schemas import PredictClientIn
from app.services.model_adapter import model_service
from app.services.risk_gate import evaluate_single_gate, get_score


router = APIRouter(prefix="/api/scoring", tags=["Scoring"])


@router.post("/predict")
def predict_single(payload: PredictClientIn):
    row_df = pd.DataFrame([{"ID_REGISTRO": payload.id_registro, **payload.features}])
    scored = model_service.predict_df(row_df)
    scores, score_label = get_score(scored)
    row_dict = scored.iloc[0].to_dict()
    gate = evaluate_single_gate(row_dict)
    return {
        "id_registro": payload.id_registro,
        "prob_target": float(row_dict["PROB_TARGET"]),
        "prioridad": str(row_dict["PRIORIDAD"]),
        "salud_crediticia_score": float(scores.iloc[0]),
        "score_etiqueta": score_label,
        "shap_top5": json.loads(str(row_dict.get("SHAP_TOP5_JSON", "[]"))),
        "model_status": model_service.get_status(),
        **gate,
    }


@router.post("/batch-csv")
async def predict_batch_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Sube un archivo .csv válido.")
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), na_values=["NA", ""])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV inválido: {exc}") from exc

    scored = model_service.predict_df(df)
    scores, _ = get_score(scored)
    results: List[dict] = []
    for idx, row in scored.iterrows():
        d = row.to_dict()
        gate = evaluate_single_gate(d)
        results.append({
            "id_registro": str(d.get("ID_REGISTRO", f"ROW_{idx}")),
            "prob_target": float(d["PROB_TARGET"]),
            "prioridad": str(d["PRIORIDAD"]),
            "salud_crediticia_score": float(scores.iloc[idx]),
            **gate,
        })
    return {
        "total_rows": len(results),
        "model_status": model_service.get_status(),
        "predictions": results,
    }
