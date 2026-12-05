"""Pydantic schemas for CRED API responses and requests."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelStatusOut(BaseModel):
    active_mode: str
    features_count: int
    version: str
    weights: Dict[str, float]
    warmed_up: bool
    prod_model_available: bool
    description: str


class ModelSwapIn(BaseModel):
    target_mode: str = Field(..., pattern="^(baseline_mvp|cred_152)$")


class ClientSummaryOut(BaseModel):
    id_registro: str
    fecha: str
    prob_target: float
    prioridad: str
    decile: int
    sbs_categoria: str
    peor_atraso_rcc: float
    apalancamiento_rcc: float
    sow_ent: float
    deuda_competencia: float
    fuga_comp_1m: int
    riesgo_fuga_score: float
    veredicto: str
    razon_gate: str
    area_destino: str
    tribu_producto: str
    pasa_gate: bool
    salud_crediticia_score: float
    ev_esperado: float
    data_source: str


class ClientDetailOut(ClientSummaryOut):
    peor_calificacion_rcc_ult12m: Optional[str] = None
    uso_tc_vs_ingreso: float
    salcap_tot_rcc: float
    saldo_vigente: float
    ingreso: float
    tasa_min_ent: float
    tasa_max_ent: float
    tasa_maxima_actual_ent: float
    ticket_promedio: float
    antiguedad_sf: float
    pg_rat_tasa_max_grp: float
    score_etiqueta: str
    shap_top5: List[Dict[str, Any]]
    workflow_routing: Dict[str, str]
    offer: Dict[str, Any]
    model_mode: str


class PortfolioOverviewOut(BaseModel):
    total_clients: int
    pct_target_alto_medio: float
    pct_target_alto: float
    avg_prob_target: float
    priority_distribution: Dict[str, int]
    pct_riesgo_fuga_competencia: float
    fuga_costosa_count: int
    fuga_conveniente_count: int
    verdict_distribution: Dict[str, int]
    sbs_distribution: Dict[str, int]
    ev_total_filtrado: float
    ev_total_sin_filtro: float
    model_status: ModelStatusOut


class CampaignSimIn(BaseModel):
    prob_min: float = Field(0.50, ge=0.05, le=0.95)
    call_capacity: int = Field(150, ge=10, le=50000)
    tribu_filter: Optional[str] = None


class CampaignSimOut(BaseModel):
    solo_propension: Dict[str, Any]
    propension_mas_riesgo_sbs: Dict[str, Any]
    calls_saved: int
    risky_disbursements_avoided: int
    eligible_clients: List[ClientSummaryOut]


class PredictClientIn(BaseModel):
    id_registro: str = "NEW_CLIENT_001"
    features: Dict[str, Any]


class AgentChatIn(BaseModel):
    question: str
    id_registro: Optional[str] = None


class AgentChatOut(BaseModel):
    intent: str
    tools_called: List[str]
    veredicto: Optional[str] = None
    answer: str
    disclaimer: str
