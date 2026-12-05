"""Database seeder for CRED (supports DATA_MODE=real and DATA_MODE=synthetic)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.models import ClientPrediction, ModelRegistryState, RiskEvaluation
from app.services.model_adapter import model_service, normalize_columns
from app.services.risk_gate import evaluate_single_gate, get_score
from app.services.synthetic import generate_synthetic_clients


def _enrich_financial_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    salcap = pd.to_numeric(out.get("SALCAP_TOT_RCC", 0.0), errors="coerce").fillna(0.0)
    saldo = pd.to_numeric(out.get("SALDO_VIGENTE", 0.0), errors="coerce").fillna(0.0)
    ingreso = pd.to_numeric(out.get("INGRESO", 1.0), errors="coerce").fillna(1.0)
    tc = pd.to_numeric(out.get("MTOUSO_TARJETA_RCC", 0.0), errors="coerce").fillna(0.0)
    sow = pd.to_numeric(out.get("SOW_ENT", 50.0), errors="coerce").fillna(50.0)
    ratio_3m = pd.to_numeric(out.get("RATIOSALDO_RCC_3M", 80.0), errors="coerce").fillna(80.0)
    tasa_act = pd.to_numeric(out.get("TASA_MAXIMA_ACTUAL_ENT", 22.0), errors="coerce").fillna(22.0)

    out["DEUDA_COMPETENCIA"] = (salcap - saldo).clip(lower=0.0).round(2)
    out["APALANCAMIENTO_RCC"] = (salcap / (ingreso + 1.0)).round(4)
    out["USO_TC_VS_INGRESO"] = (tc / (ingreso + 1.0)).round(4)
    out["FUGA_COMP_1M"] = ((sow < 50.0) & (ratio_3m > 80.0)).astype(int)
    out["PG_RAT_TASA_MAX_GRP"] = (tasa_act / max(float(tasa_act.median()), 1.0)).round(3)

    # Composite competitor-flight risk score (0..1)
    sow_risk = (100.0 - sow.clip(0.0, 100.0)) / 100.0
    comp_share = (out["DEUDA_COMPETENCIA"] / (salcap + 1.0)).clip(0.0, 1.0)
    rate_pressure = (out["PG_RAT_TASA_MAX_GRP"] - 1.0).clip(0.0, 1.0)
    out["RIESGO_FUGA_SCORE"] = np.clip(0.45 * sow_risk + 0.35 * comp_share + 0.20 * rate_pressure, 0.0, 1.0).round(4)
    return out


def seed_database(db: Session, mode: str = "real", reset: bool = True) -> Dict[str, int]:
    """Populate Supabase Postgres / local DB from real sample_input.csv or synthetic generator."""
    Base.metadata.create_all(bind=engine)

    if mode == "real":
        s_path = Path(settings.sample_input_path)
        if not s_path.exists():
            raise FileNotFoundError(f"No existe {s_path} para DATA_MODE=real")
        raw_df = normalize_columns(pd.read_csv(s_path, na_values=["NA", ""]))
        # Also append the 5 demo showcase clients in local real mode if desired, keeping real rows intact
        data_source = "real"
    else:
        raw_df = generate_synthetic_clients(n_rows=240, seed=42)
        data_source = "synthetic"

    scored_df = model_service.predict_df(raw_df)
    scored_df = _enrich_financial_columns(scored_df)

    # Ensure showcase DEMO_03_DEJAR_IR demonstrates high propensity + Deficiente -> Dejar ir
    m3 = scored_df["ID_REGISTRO"] == "DEMO_03_DEJAR_IR"
    if m3.any():
        scored_df.loc[m3, "PROB_TARGET"] = np.maximum(scored_df.loc[m3, "PROB_TARGET"], 0.92)
        scored_df.loc[m3, "PRIORIDAD"] = "Alta"

    scored_df["decile"] = (
        pd.qcut(scored_df["PROB_TARGET"].rank(method="first"), q=min(10, len(scored_df)), labels=False) + 1
    ).astype(int)
    scores, score_label = get_score(scored_df)
    scored_df["SALUD_CREDITICIA_SCORE"] = scores
    scored_df["SCORE_ETIQUETA"] = score_label

    if reset:
        db.query(RiskEvaluation).delete()
        db.query(ClientPrediction).delete()
        db.commit()

    inserted = 0
    status = model_service.get_status()
    for _, row in scored_df.iterrows():
        row_dict = row.to_dict()
        gate = evaluate_single_gate(row_dict)

        client = ClientPrediction(
            id_registro=str(row_dict["ID_REGISTRO"]),
            fecha=str(row_dict.get("FECHA", "2025-09-30")),
            prob_target=float(row_dict["PROB_TARGET"]),
            prioridad=str(row_dict["PRIORIDAD"]),
            decile=int(row_dict["decile"]),
            model_mode=status["active_mode"],
            peor_calificacion_rcc_ult12m=(
                None if pd.isna(row_dict.get("PEOR_CALIFICACION_RCC_ULT12M"))
                else str(row_dict.get("PEOR_CALIFICACION_RCC_ULT12M"))
            ),
            sbs_categoria=gate["sbs_categoria"],
            peor_atraso_rcc=float(row_dict.get("PEOR_ATRASO_RCC", 0.0) or 0.0),
            apalancamiento_rcc=float(row_dict.get("APALANCAMIENTO_RCC", 0.0) or 0.0),
            uso_tc_vs_ingreso=float(row_dict.get("USO_TC_VS_INGRESO", 0.0) or 0.0),
            sow_ent=float(row_dict.get("SOW_ENT", 50.0) or 50.0),
            salcap_tot_rcc=float(row_dict.get("SALCAP_TOT_RCC", 0.0) or 0.0),
            saldo_vigente=float(row_dict.get("SALDO_VIGENTE", 0.0) or 0.0),
            deuda_competencia=float(row_dict.get("DEUDA_COMPETENCIA", 0.0) or 0.0),
            ingreso=float(row_dict.get("INGRESO", 0.0) or 0.0),
            tasa_min_ent=float(row_dict.get("TASA_MIN_ENT", 15.0) or 15.0),
            tasa_max_ent=float(row_dict.get("TASA_MAX_ENT", 30.0) or 30.0),
            tasa_maxima_actual_ent=float(row_dict.get("TASA_MAXIMA_ACTUAL_ENT", 22.0) or 22.0),
            ticket_promedio=float(row_dict.get("TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL", 15000.0) or 15000.0),
            antiguedad_sf=float(row_dict.get("ANTIGUEDAD_SF", 60.0) or 60.0),
            fuga_comp_1m=int(row_dict.get("FUGA_COMP_1M", 0) or 0),
            riesgo_fuga_score=float(row_dict.get("RIESGO_FUGA_SCORE", 0.0) or 0.0),
            pg_rat_tasa_max_grp=float(row_dict.get("PG_RAT_TASA_MAX_GRP", 1.0) or 1.0),
            genero=None if pd.isna(row_dict.get("GENERO")) else str(row_dict.get("GENERO")),
            edad=None if pd.isna(row_dict.get("EDAD")) else int(row_dict.get("EDAD")),
            shap_top5_json=str(row_dict.get("SHAP_TOP5_JSON", "[]")),
            data_source=data_source,
        )
        db.add(client)
        db.flush()

        risk = RiskEvaluation(
            client_id=client.id,
            veredicto=gate["veredicto"],
            razon_gate=gate["razon_gate"],
            area_destino=gate["area_destino"],
            tribu_producto=gate["tribu_producto"],
            pasa_gate=gate["pasa_gate"],
            salud_crediticia_score=float(row_dict["SALUD_CREDITICIA_SCORE"]),
            score_etiqueta=str(row_dict["SCORE_ETIQUETA"]),
            ev_esperado=gate["ev_esperado"],
        )
        db.add(risk)
        inserted += 1

    # Upsert model registry state
    db.query(ModelRegistryState).delete()
    db.add(
        ModelRegistryState(
            active_mode=status["active_mode"],
            features_count=status["features_count"],
            version=status["version"],
            weights_json=json.dumps(status["weights"]),
        )
    )
    db.commit()
    return {"inserted": inserted, "mode": data_source}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "synthetic"], default=settings.data_mode)
    args = parser.parse_args()
    db = SessionLocal()
    try:
        res = seed_database(db, mode=args.mode, reset=True)
        print(json.dumps(res, ensure_ascii=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
