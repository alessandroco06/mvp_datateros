"""Automated tests for CRED backend: Risk Gate, ModelAdapter, Seed, API, and Analista Virtual."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.config import settings
from app.database import SessionLocal
from app.main import app
from app.services.risk_gate import evaluate_single_gate, get_score
from app.services.seed import seed_database


client = TestClient(app)


def test_risk_gate_high_propensity_deficiente_is_dejar_ir():
    res = evaluate_single_gate({
        "PROB_TARGET": 0.94,
        "PEOR_CALIFICACION_RCC_ULT12M": "2.DEFICIENTE",
        "PEOR_ATRASO_RCC": 45,
        "APALANCAMIENTO_RCC": 8.0,
        "USO_TC_VS_INGRESO": 0.5,
        "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL": 20000,
        "SOW_ENT": 40,
    })
    assert res["veredicto"] == "Dejar ir / No priorizar"
    assert res["pasa_gate"] is False


def test_risk_gate_normal_healthy_is_mantener():
    res = evaluate_single_gate({
        "PROB_TARGET": 0.82,
        "PEOR_CALIFICACION_RCC_ULT12M": "0.NORMAL",
        "PEOR_ATRASO_RCC": 0,
        "APALANCAMIENTO_RCC": 4.0,
        "USO_TC_VS_INGRESO": 0.3,
        "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL": 25000,
        "SOW_ENT": 35,
    })
    assert res["veredicto"] == "Mantener y acelerar"
    assert res["pasa_gate"] is True


def test_pluggable_bank_score():
    df = pd.DataFrame([
        {"APALANCAMIENTO_RCC": 5.0, "PEOR_ATRASO_RCC": 0, "USO_TC_VS_INGRESO": 0.2, "ANTIGUEDAD_SF": 100, "BANK_SCORE": 91.5},
    ])
    scores, label = get_score(df)
    assert float(scores.iloc[0]) == 91.5
    assert "BANK_SCORE" in label


def test_seed_synthetic_and_api_endpoints():
    db = SessionLocal()
    try:
        out = seed_database(db, mode="synthetic", reset=True)
        assert out["inserted"] >= 240
    finally:
        db.close()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["db_ok"] is True

    r_ov = client.get("/api/portfolio/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["total_clients"] >= 240
    assert "pct_target_alto_medio" in ov
    assert "pct_riesgo_fuga_competencia" in ov

    r_detail = client.get("/api/portfolio/clients/DEMO_03_DEJAR_IR")
    assert r_detail.status_code == 200
    assert r_detail.json()["veredicto"] == "Dejar ir / No priorizar"

    r_sim = client.post("/api/portfolio/campaign/simulate", json={"prob_min": 0.5, "call_capacity": 100})
    assert r_sim.status_code == 200
    assert r_sim.json()["propension_mas_riesgo_sbs"]["desembolsos_riesgosos"] == 0

    r_chat = client.post("/api/agent/chat", json={"question": "¿Conviene retener a este cliente?", "id_registro": "DEMO_03_DEJAR_IR"})
    assert r_chat.status_code == 200
    assert "Dejar ir" in r_chat.json()["answer"]

    r_gov = client.get("/api/governance/risk-gate")
    assert r_gov.status_code == 200
    assert "GENERO" in r_gov.json()["protected_attributes_excluded_from_gate"]


def test_model_hot_swap_and_batch_csv():
    r_swap = client.post("/api/model/swap", json={"target_mode": "cred_152"})
    assert r_swap.status_code == 200
    assert r_swap.json()["active_mode"] == "cred_152"
    assert r_swap.json()["features_count"] == 152

    r_back = client.post("/api/model/swap", json={"target_mode": "baseline_mvp"})
    assert r_back.status_code == 200
    assert r_back.json()["active_mode"] == "baseline_mvp"

    sample_bytes = Path(settings.sample_input_path).read_bytes()
    r_csv = client.post(
        "/api/scoring/batch-csv",
        files={"file": ("sample_input.csv", io.BytesIO(sample_bytes), "text/csv")},
    )
    assert r_csv.status_code == 200
    assert r_csv.json()["total_rows"] == 15
