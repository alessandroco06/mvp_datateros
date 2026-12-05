"""Portfolio overview, client detail, campaign simulator, and CSV export endpoints."""
from __future__ import annotations

import csv
import io
import json
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app.models import ClientPrediction
from app.schemas import (
    CampaignSimIn,
    CampaignSimOut,
    ClientDetailOut,
    ClientSummaryOut,
    PortfolioOverviewOut,
)
from app.services.model_adapter import model_service
from app.services.risk_gate import compute_workflow_routing


router = APIRouter(prefix="/api/portfolio", tags=["Portfolio & Campaign"])


def _to_summary(c: ClientPrediction) -> ClientSummaryOut:
    ev = c.risk_eval
    return ClientSummaryOut(
        id_registro=c.id_registro,
        fecha=c.fecha,
        prob_target=c.prob_target,
        prioridad=c.prioridad,
        decile=c.decile,
        sbs_categoria=c.sbs_categoria,
        peor_atraso_rcc=c.peor_atraso_rcc,
        apalancamiento_rcc=c.apalancamiento_rcc,
        sow_ent=c.sow_ent,
        deuda_competencia=c.deuda_competencia,
        fuga_comp_1m=c.fuga_comp_1m,
        riesgo_fuga_score=c.riesgo_fuga_score,
        veredicto=ev.veredicto if ev else "Evaluar con cautela en Créditos",
        razon_gate=ev.razon_gate if ev else "",
        area_destino=ev.area_destino if ev else "Créditos / Riesgos",
        tribu_producto=ev.tribu_producto if ev else "Tribu Préstamos Personales & Convenios",
        pasa_gate=bool(ev.pasa_gate) if ev else False,
        salud_crediticia_score=ev.salud_crediticia_score if ev else 50.0,
        ev_esperado=ev.ev_esperado if ev else 0.0,
        data_source=c.data_source,
    )


@router.get("/overview", response_model=PortfolioOverviewOut)
def get_overview(db: Session = Depends(get_db)):
    clients = db.query(ClientPrediction).options(joinedload(ClientPrediction.risk_eval)).all()
    total = len(clients)
    if total == 0:
        return PortfolioOverviewOut(
            total_clients=0,
            pct_target_alto_medio=0.0,
            pct_target_alto=0.0,
            avg_prob_target=0.0,
            priority_distribution={"Alta": 0, "Media": 0, "Baja": 0},
            pct_riesgo_fuga_competencia=0.0,
            fuga_costosa_count=0,
            fuga_conveniente_count=0,
            verdict_distribution={},
            sbs_distribution={},
            ev_total_filtrado=0.0,
            ev_total_sin_filtro=0.0,
            model_status=model_service.get_status(),
        )

    prio_dist = {"Alta": 0, "Media": 0, "Baja": 0}
    verdict_dist: dict[str, int] = {}
    sbs_dist: dict[str, int] = {}
    high_flight = 0
    fuga_costosa = 0
    fuga_conveniente = 0
    ev_filtrado = 0.0
    ev_sin_filtro = 0.0
    prob_sum = 0.0

    for c in clients:
        prob_sum += c.prob_target
        prio_dist[c.prioridad] = prio_dist.get(c.prioridad, 0) + 1
        sbs_dist[c.sbs_categoria] = sbs_dist.get(c.sbs_categoria, 0) + 1
        if c.riesgo_fuga_score >= 0.45 or c.fuga_comp_1m == 1:
            high_flight += 1
        ev = c.risk_eval
        if ev:
            verdict_dist[ev.veredicto] = verdict_dist.get(ev.veredicto, 0) + 1
            ev_sin_filtro += ev.ev_esperado
            if ev.pasa_gate:
                ev_filtrado += ev.ev_esperado
            if c.fuga_comp_1m == 1 or c.riesgo_fuga_score >= 0.50:
                if ev.pasa_gate:
                    fuga_costosa += 1
                else:
                    fuga_conveniente += 1

    alto_medio = prio_dist.get("Alta", 0) + prio_dist.get("Media", 0)
    return PortfolioOverviewOut(
        total_clients=total,
        pct_target_alto_medio=round(100.0 * alto_medio / total, 1),
        pct_target_alto=round(100.0 * prio_dist.get("Alta", 0) / total, 1),
        avg_prob_target=round(100.0 * prob_sum / total, 1),
        priority_distribution=prio_dist,
        pct_riesgo_fuga_competencia=round(100.0 * high_flight / total, 1),
        fuga_costosa_count=fuga_costosa,
        fuga_conveniente_count=fuga_conveniente,
        verdict_distribution=verdict_dist,
        sbs_distribution=sbs_dist,
        ev_total_filtrado=round(ev_filtrado, 2),
        ev_total_sin_filtro=round(ev_sin_filtro, 2),
        model_status=model_service.get_status(),
    )


@router.get("/clients", response_model=List[ClientSummaryOut])
def list_clients(
    veredicto: Optional[str] = Query(None),
    sbs_categoria: Optional[str] = Query(None),
    prioridad: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    clients = (
        db.query(ClientPrediction)
        .options(joinedload(ClientPrediction.risk_eval))
        .order_by(ClientPrediction.prob_target.desc())
        .all()
    )
    filtered = []
    for c in clients:
        if veredicto and (not c.risk_eval or c.risk_eval.veredicto != veredicto):
            continue
        if sbs_categoria and c.sbs_categoria != sbs_categoria:
            continue
        if prioridad and c.prioridad != prioridad:
            continue
        if search and search.strip().lower() not in c.id_registro.lower():
            continue
        filtered.append(_to_summary(c))
    return filtered[offset : offset + limit]


@router.get("/clients/{id_registro}", response_model=ClientDetailOut)
def get_client_detail(id_registro: str, db: Session = Depends(get_db)):
    c = (
        db.query(ClientPrediction)
        .options(joinedload(ClientPrediction.risk_eval))
        .filter(ClientPrediction.id_registro == id_registro)
        .first()
    )
    if c is None:
        raise HTTPException(status_code=404, detail=f"Cliente {id_registro} no encontrado")

    summary = _to_summary(c)
    ev = c.risk_eval
    veredicto = summary.veredicto
    allowed_offer = veredicto in {"Mantener y acelerar", "Evaluar con cautela en Créditos"}
    ticket_sug = round(c.ticket_promedio * (0.75 if veredicto == "Evaluar con cautela en Créditos" else 1.0), 2)
    offer = (
        {
            "oferta_permitida": True,
            "tasa_min": round(c.tasa_min_ent, 2),
            "tasa_max": round(c.tasa_max_ent, 2),
            "ticket_sugerido": ticket_sug,
            "guion_comercial": (
                f"Hola, te contactamos de tu entidad. Queremos ofrecerte una evaluación preferencial "
                f"desde {c.tasa_min_ent:.1f}% por hasta S/ {ticket_sug:,.0f}."
            ),
        }
        if allowed_offer
        else {
            "oferta_permitida": False,
            "nota_riesgos": "Bloqueo comercial por política SBS. Derivar exposición vigente a Riesgos / Recuperaciones.",
        }
    )

    return ClientDetailOut(
        **summary.model_dump(),
        peor_calificacion_rcc_ult12m=c.peor_calificacion_rcc_ult12m,
        uso_tc_vs_ingreso=c.uso_tc_vs_ingreso,
        salcap_tot_rcc=c.salcap_tot_rcc,
        saldo_vigente=c.saldo_vigente,
        ingreso=c.ingreso,
        tasa_min_ent=c.tasa_min_ent,
        tasa_max_ent=c.tasa_max_ent,
        tasa_maxima_actual_ent=c.tasa_maxima_actual_ent,
        ticket_promedio=c.ticket_promedio,
        antiguedad_sf=c.antiguedad_sf,
        pg_rat_tasa_max_grp=c.pg_rat_tasa_max_grp,
        score_etiqueta=ev.score_etiqueta if ev else "Score interno de referencia (proxy)",
        shap_top5=json.loads(c.shap_top5_json or "[]"),
        workflow_routing=compute_workflow_routing(veredicto, summary.tribu_producto),
        offer=offer,
        model_mode=c.model_mode,
    )


@router.post("/campaign/simulate", response_model=CampaignSimOut)
def simulate_campaign(payload: CampaignSimIn, db: Session = Depends(get_db)):
    clients = (
        db.query(ClientPrediction)
        .options(joinedload(ClientPrediction.risk_eval))
        .order_by(ClientPrediction.prob_target.desc())
        .all()
    )
    if payload.tribu_filter:
        clients = [c for c in clients if c.risk_eval and c.risk_eval.tribu_producto == payload.tribu_filter]

    only_prop = [c for c in clients if c.prob_target >= payload.prob_min][: payload.call_capacity]
    gated = [
        c for c in clients if c.prob_target >= payload.prob_min and c.risk_eval and c.risk_eval.pasa_gate
    ][: payload.call_capacity]

    call_cost = 12.0
    risky_avoided = sum(1 for c in only_prop if not (c.risk_eval and c.risk_eval.pasa_gate))
    calls_saved = max(0, len(only_prop) - len(gated))

    return CampaignSimOut(
        solo_propension={
            "llamadas": len(only_prop),
            "desembolsos_esperados": round(sum(c.prob_target for c in only_prop), 1),
            "ev_neto_soles": round(sum((c.risk_eval.ev_esperado if c.risk_eval else 0.0) for c in only_prop) - len(only_prop) * call_cost, 0),
            "desembolsos_riesgosos": risky_avoided,
        },
        propension_mas_riesgo_sbs={
            "llamadas": len(gated),
            "desembolsos_esperados": round(sum(c.prob_target for c in gated), 1),
            "ev_neto_soles": round(sum((c.risk_eval.ev_esperado if c.risk_eval else 0.0) for c in gated) - len(gated) * call_cost, 0),
            "desembolsos_riesgosos": 0,
        },
        calls_saved=calls_saved,
        risky_disbursements_avoided=risky_avoided,
        eligible_clients=[_to_summary(c) for c in gated[:100]],
    )


@router.get("/campaign/export")
def export_campaign_csv(
    prob_min: float = Query(0.50, ge=0.05, le=0.95),
    db: Session = Depends(get_db),
):
    clients = (
        db.query(ClientPrediction)
        .options(joinedload(ClientPrediction.risk_eval))
        .filter(ClientPrediction.prob_target >= prob_min)
        .order_by(ClientPrediction.prob_target.desc())
        .all()
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "ID_REGISTRO", "PROB_TARGET", "PRIORIDAD", "SBS_CATEGORIA",
        "PEOR_ATRASO_RCC", "SOW_ENT", "VEREDICTO", "AREA_DESTINO", "TRIBU_PRODUCTO", "EV_ESPERADO"
    ])
    for c in clients:
        ev = c.risk_eval
        if ev and ev.pasa_gate:
            writer.writerow([
                c.id_registro, c.prob_target, c.prioridad, c.sbs_categoria,
                c.peor_atraso_rcc, c.sow_ent, ev.veredicto, ev.area_destino, ev.tribu_producto, ev.ev_esperado
            ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cred_campana_filtrada.csv"},
    )
