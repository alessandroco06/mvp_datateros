"""Deterministic Risk Gate (SBS + leverage + delay + competitor flight) for CRED.

Never trained on TARGET; never uses GENERO or EDAD in decisions.
Emits explicit verdicts:
- 'Mantener y acelerar'
- 'Evaluar con cautela en Créditos'
- 'Dejar ir / No priorizar'
- 'Derivar a Créditos' (missing SBS)
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


SBS_MAP = {
    "0.NORMAL": "Normal",
    "NORMAL": "Normal",
    "1.CPP": "CPP",
    "CPP": "CPP",
    "2.DEFICIENTE": "Deficiente",
    "DEFICIENTE": "Deficiente",
    "3.DUDOSO": "Dudoso",
    "DUDOSO": "Dudoso",
    "4.EN PERDIDA": "Pérdida",
    "4.PERDIDA": "Pérdida",
    "PERDIDA": "Pérdida",
    "PÉRDIDA": "Pérdida",
    "8.SIN CALIFICACION": "Sin información",
}

BAD_SBS = {"Deficiente", "Dudoso", "Pérdida"}

PROVISION_BY_SBS = {
    "Normal": 0.01,
    "CPP": 0.05,
    "Deficiente": 0.25,
    "Dudoso": 0.60,
    "Pérdida": 1.00,
    "Sin información": 0.10,
}

NET_MARGIN_RATE = 0.14
PROXY_SCORE_LABEL = "Score interno de referencia (proxy), sustituible por el score propio del banco"


def map_sbs_category(raw_val: Any) -> str:
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return "Sin información"
    key = str(raw_val).strip().upper()
    if not key or key in {"NAN", "NONE", "NA", "NULL"}:
        return "Sin información"
    return SBS_MAP.get(key, "Sin información")


def _num_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default).clip(lower=0.0)
    return pd.Series(default, index=df.index, dtype=float)


def get_score(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    """Compute 0-100 credit-health score, using BANK_SCORE if present."""
    if "APALANCAMIENTO_RCC" in df.columns:
        apal = _num_col(df, "APALANCAMIENTO_RCC", 0.0)
    else:
        salcap = _num_col(df, "SALCAP_TOT_RCC", 0.0)
        ing = _num_col(df, "INGRESO", 1.0)
        apal = (salcap / (ing + 1.0)).clip(lower=0.0)

    if "USO_TC_VS_INGRESO" in df.columns:
        uso_tc = _num_col(df, "USO_TC_VS_INGRESO", 0.0)
    else:
        tc = _num_col(df, "MTOUSO_TARJETA_RCC", 0.0)
        ing = _num_col(df, "INGRESO", 1.0)
        uso_tc = (tc / (ing + 1.0)).clip(lower=0.0)

    atraso = _num_col(df, "PEOR_ATRASO_RCC", 0.0)
    antig = _num_col(df, "ANTIGUEDAD_SF", 60.0)

    proxy = 100.0 * (
        0.35 * (1.0 - (apal / 30.0).clip(0.0, 1.0))
        + 0.35 * (1.0 - (atraso / 90.0).clip(0.0, 1.0))
        + 0.15 * (1.0 - (uso_tc / 4.0).clip(0.0, 1.0))
        + 0.15 * (antig / 180.0).clip(0.0, 1.0)
    )
    proxy = proxy.round(1)

    if "BANK_SCORE" in df.columns and df["BANK_SCORE"].notna().any():
        bank = pd.to_numeric(df["BANK_SCORE"], errors="coerce").fillna(proxy).clip(0.0, 100.0).round(1)
        return bank, "Score propio del banco (BANK_SCORE)"
    return proxy, PROXY_SCORE_LABEL


def assign_tribu_producto(row: Dict[str, Any]) -> str:
    ticket = float(row.get("TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL", 15000.0) or 15000.0)
    uso_tc = float(row.get("USO_TC_VS_INGRESO", 0.0) or 0.0)
    sow = float(row.get("SOW_ENT", 50.0) or 50.0)
    if ticket >= 40000:
        return "Tribu Banca Empresa / Capital de Trabajo"
    if uso_tc >= 0.8:
        return "Tribu Tarjetas & Consolidación de Deuda"
    if sow < 45:
        return "Tribu Retención & Compra de Deuda"
    return "Tribu Préstamos Personales & Convenios"


def evaluate_single_gate(row: Dict[str, Any]) -> Dict[str, Any]:
    prob = float(row.get("PROB_TARGET", 0.0) or 0.0)
    prob_pct = prob * 100.0
    sbs = map_sbs_category(row.get("PEOR_CALIFICACION_RCC_ULT12M"))
    atraso = float(row.get("PEOR_ATRASO_RCC", 0.0) or 0.0)
    apal = float(row.get("APALANCAMIENTO_RCC", 0.0) or 0.0)
    uso_tc = float(row.get("USO_TC_VS_INGRESO", 0.0) or 0.0)
    ticket = float(row.get("TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL", 15000.0) or 15000.0)
    tribu = assign_tribu_producto(row)

    if sbs == "Sin información":
        veredicto = "Evaluar con cautela en Créditos"
        razon = (
            f"Probabilidad de solicitar crédito de {prob_pct:.0f} %, pero sin calificación SBS registrada: "
            "derivar a Créditos para validación antes de ofertar."
        )
        area = "Créditos / Riesgos"
        pasa = False
    elif sbs in BAD_SBS or atraso > 30:
        motivo = f"calificación SBS {sbs}" if sbs in BAD_SBS else f"atraso máximo de {int(round(atraso))} días"
        veredicto = "Dejar ir / No priorizar"
        razon = (
            f"Aunque tiene {prob_pct:.0f} % de probabilidad de pedir crédito, presenta {motivo}: "
            "no conviene competir por nuevo préstamo; si migra a la competencia, es riesgo transferido."
        )
        area = "Riesgos / Recuperaciones"
        pasa = False
    elif sbs == "CPP" or atraso > 8 or apal > 12.0 or uso_tc > 1.5:
        triggers = []
        if sbs == "CPP":
            triggers.append("SBS CPP")
        if atraso > 8:
            triggers.append(f"atraso de {int(round(atraso))} días")
        if apal > 12.0:
            triggers.append(f"apalancamiento {apal:.1f}x")
        if uso_tc > 1.5:
            triggers.append(f"uso TC {uso_tc:.1f}x")
        veredicto = "Evaluar con cautela en Créditos"
        razon = (
            f"Propensión de {prob_pct:.0f} % con señales de alerta ({', '.join(triggers)}): "
            "pre-evaluar en Créditos con ticket conservador y tasa ajustada antes de empujar a Comercial."
        )
        area = "Créditos / Riesgos → Comercial"
        pasa = True
    else:
        veredicto = "Mantener y acelerar"
        razon = (
            f"Propensión de {prob_pct:.0f} %, SBS Normal y {int(round(atraso))} días de atraso: "
            "cliente sano para retención prioritaria por Comercial y estructuración en Tribus."
        )
        area = "Comercial → Tribus de Producto"
        pasa = True

    prov = PROVISION_BY_SBS.get(sbs, 0.10)
    ev = round(prob * ticket * (NET_MARGIN_RATE - prov), 2)

    return {
        "sbs_categoria": sbs,
        "veredicto": veredicto,
        "razon_gate": razon,
        "area_destino": area,
        "tribu_producto": tribu,
        "pasa_gate": pasa,
        "ev_esperado": ev,
    }


def compute_workflow_routing(veredicto: str, tribu: str) -> Dict[str, str]:
    if veredicto == "Mantener y acelerar":
        return {
            "comercial": "Prioridad Alta: contactar por llamada/WhatsApp con oferta competitiva de retención.",
            "creditos_riesgos": "Validación ágil de capacidad de pago vigente.",
            "tribus_producto": f"Desembolsar vía {tribu} con mejora de tasa o plazo.",
        }
    if veredicto == "Evaluar con cautela en Créditos":
        return {
            "comercial": "Pausar oferta cerrada hasta recibir luz verde de Créditos.",
            "creditos_riesgos": "Revisar sustento de ingresos, SBS y nivel de apalancamiento antes de aprobar.",
            "tribus_producto": f"Estructurar alternativa conservadora en {tribu} (ticket acotado).",
        }
    return {
        "comercial": "NO competir por nuevo crédito ni activar campaña de retención.",
        "creditos_riesgos": "Bloqueo preventivo de originación nueva; gestionar exposición vigente.",
        "tribus_producto": "No aplica estructuración de nuevo desembolso.",
    }
