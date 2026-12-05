"""Grounded Analista Virtual agent service over Postgres + Risk Gate."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.models import AgentInteractionLog, ClientPrediction
from app.services.risk_gate import evaluate_single_gate


DISCLAIMER = "Recomendación de apoyo; la decisión final es del área de Créditos."

QUICK_QUESTIONS = [
    "¿Conviene retener a este cliente?",
    "¿Por qué tiene esta probabilidad?",
    "¿Qué dice su calificación SBS y atraso?",
    "¿Cuál es su riesgo de fuga a la competencia?",
    "¿Qué debe revisar Créditos y Riesgos?",
    "¿Qué pasa si su deuda sube 20 %?",
    "¿Cuántos clientes del top no conviene retener?",
]

FEATURE_LABELS_ES = {
    "NRO_MESES_ACTIVO_ENT_ULT60M": "Meses activo en la entidad (60M)",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Frecuencia de desembolsos recientes",
    "RATIOSALDO_RCC_3M": "Tendencia de saldo en el sistema (3M)",
    "MTOUSO_TARJETA_RCC": "Uso de tarjetas de crédito (RCC)",
    "SOW_ENT": "Share of Wallet en la entidad",
    "SALDO_VIGENTE": "Saldo vigente en la entidad",
    "SALCAP_TOT_RCC": "Deuda capital total en el sistema",
    "TASA_MIN_ENT": "Tasa mínima histórica",
    "TASA_MAX_ENT": "Tasa máxima histórica",
    "PEOR_ATRASO_RCC": "Peor atraso registrado (días)",
}


def _detect_intent(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ["cuántos", "cuantos", "cartera", "top", "portafolio"]):
        return "portfolio_stats"
    if any(k in q for k in ["deuda sube", "20 %", "20%"]):
        return "what_if_debt"
    if any(k in q for k in ["fuga", "competencia", "sow"]):
        return "competitor_flight"
    if any(k in q for k in ["sbs", "atraso", "calificación", "calificacion"]):
        return "sbs_profile"
    if any(k in q for k in ["por qué", "por que", "probabilidad", "driver", "shap"]):
        return "explain_propensity"
    if any(k in q for k in ["créditos", "creditos", "riesgos", "revisar", "tribu"]):
        return "workflow_routing"
    if any(k in q for k in ["conviene", "retener", "prestar", "veredicto"]):
        return "retain_verdict"
    return "general_summary"


def answer_agent_query(db: Session, question: str, id_registro: Optional[str] = None) -> Dict[str, Any]:
    intent = _detect_intent(question)
    tools_called: List[str] = []
    veredicto: Optional[str] = None

    if intent == "portfolio_stats":
        tools_called.append("get_portfolio_risk_summary")
        clients = db.query(ClientPrediction).all()
        total = len(clients)
        high_prop = [c for c in clients if c.prob_target >= 0.50]
        dejar_ir = [c for c in high_prop if c.risk_eval and c.risk_eval.veredicto == "Dejar ir / No priorizar"]
        cautela = [c for c in high_prop if c.risk_eval and c.risk_eval.veredicto == "Evaluar con cautela en Créditos"]
        answer = (
            f"De **{total}** clientes en cartera, **{len(high_prop)}** tienen propensión ≥ 50 % a pedir crédito. "
            f"Sin embargo, **{len(dejar_ir)}** deben ir a **Dejar ir / No priorizar** por riesgo SBS/atraso y "
            f"**{len(cautela)}** requieren **Evaluar con cautela en Créditos**."
        )
    elif not id_registro:
        answer = "Selecciona un cliente por `ID_REGISTRO` para evaluar su propensión junto con su riesgo SBS, o consulta por la cartera total."
    else:
        client = db.query(ClientPrediction).filter(ClientPrediction.id_registro == id_registro.strip()).first()
        if client is None or client.risk_eval is None:
            answer = f"No se encontró el cliente `{id_registro}` en la base de datos."
        else:
            ev = client.risk_eval
            veredicto = ev.veredicto
            prob_pct = client.prob_target * 100.0
            if intent == "retain_verdict":
                tools_called.extend(["get_prediction", "get_risk_gate"])
                answer = (
                    f"**Veredicto: {ev.veredicto}** (Ruta: {ev.area_destino}). "
                    f"Propensión `PROB_TARGET`: **{prob_pct:.1f} %** (prioridad {client.prioridad}). "
                    f"{ev.razon_gate}"
                )
            elif intent == "explain_propensity":
                tools_called.extend(["get_prediction", "get_shap_drivers"])
                shap_items = json.loads(client.shap_top5_json or "[]")
                labels = [
                    f"{FEATURE_LABELS_ES.get(x['feature'], x['feature'])} ({'+' if x['shap'] >= 0 else ''}{x['shap']:.3f})"
                    for x in shap_items[:3]
                ]
                answer = (
                    f"La probabilidad de solicitar crédito es **{prob_pct:.1f} %** (decil {client.decile}). "
                    f"Principales impulsores del modelo: {', '.join(labels) if labels else 'actividad histórica en la entidad'}."
                )
            elif intent == "sbs_profile":
                tools_called.append("get_sbs_profile")
                answer = (
                    f"Clasificación SBS (12M): **{client.sbs_categoria}** (`{client.peor_calificacion_rcc_ult12m}`), "
                    f"peor atraso: **{int(round(client.peor_atraso_rcc))} días**, "
                    f"apalancamiento: **{client.apalancamiento_rcc:.1f}x ingreso**. "
                    f"Veredicto del Risk Gate: **{ev.veredicto}**."
                )
            elif intent == "competitor_flight":
                tools_called.append("get_competitor_flight")
                answer = (
                    f"Riesgo de fuga a la competencia: **{client.riesgo_fuga_score * 100:.1f} %** "
                    f"(SOW entidad: **{client.sow_ent:.1f} %**, deuda en competencia: **S/ {client.deuda_competencia:,.0f}**, "
                    f"`FUGA_COMP_1M={client.fuga_comp_1m}`). "
                    f"Según su SBS ({client.sbs_categoria}), el veredicto es **{ev.veredicto}**."
                )
            elif intent == "workflow_routing":
                tools_called.append("get_workflow_routing")
                answer = (
                    f"Flujo operativo para **{ev.veredicto}**: **Comercial** → **Créditos/Riesgos** → **{ev.tribu_producto}**. "
                    f"Motivo: {ev.razon_gate}"
                )
            elif intent == "what_if_debt":
                tools_called.append("simulate_what_if")
                sim_row = {
                    "PROB_TARGET": client.prob_target,
                    "PEOR_CALIFICACION_RCC_ULT12M": client.peor_calificacion_rcc_ult12m,
                    "PEOR_ATRASO_RCC": client.peor_atraso_rcc,
                    "APALANCAMIENTO_RCC": client.apalancamiento_rcc * 1.20,
                    "USO_TC_VS_INGRESO": client.uso_tc_vs_ingreso,
                    "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL": client.ticket_promedio,
                    "SOW_ENT": client.sow_ent,
                }
                sim_gate = evaluate_single_gate(sim_row)
                answer = (
                    f"Si la deuda total sube **20 %** (apalancamiento pasa de {client.apalancamiento_rcc:.1f}x a "
                    f"{client.apalancamiento_rcc * 1.2:.1f}x), el veredicto sería **{sim_gate['veredicto']}** "
                    f"(EV estimado: S/ {sim_gate['ev_esperado']:,.0f})."
                )
            else:
                tools_called.extend(["get_prediction", "get_sbs_profile", "get_risk_gate"])
                answer = (
                    f"Cliente **{client.id_registro}**: `PROB_TARGET` = **{prob_pct:.1f} %**, SBS = **{client.sbs_categoria}**, "
                    f"SOW = **{client.sow_ent:.1f} %**. Veredicto: **{ev.veredicto}** — {ev.razon_gate}"
                )

    log = AgentInteractionLog(
        id_registro=id_registro,
        question=question,
        intent=intent,
        tools_called_json=json.dumps(tools_called),
        veredicto=veredicto,
        answer=answer,
    )
    db.add(log)
    db.commit()

    return {
        "intent": intent,
        "tools_called": tools_called,
        "veredicto": veredicto,
        "answer": answer,
        "disclaimer": DISCLAIMER,
    }
