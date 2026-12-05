"""SQLAlchemy ORM models for CRED (clients, Risk Gate evaluations, agent logs, model state)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class ClientPrediction(Base):
    __tablename__ = "client_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    id_registro: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    fecha: Mapped[str] = mapped_column(String(32), nullable=False, default="2025-09-30")
    prob_target: Mapped[float] = mapped_column(Float, nullable=False)
    prioridad: Mapped[str] = mapped_column(String(16), nullable=False)
    decile: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    model_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="baseline_mvp")

    # SBS & Financial profile
    peor_calificacion_rcc_ult12m: Mapped[str | None] = mapped_column(String(32), nullable=True)
    sbs_categoria: Mapped[str] = mapped_column(String(32), nullable=False, default="Sin información")
    peor_atraso_rcc: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    apalancamiento_rcc: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    uso_tc_vs_ingreso: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    sow_ent: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    salcap_tot_rcc: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    saldo_vigente: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    deuda_competencia: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ingreso: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    tasa_min_ent: Mapped[float] = mapped_column(Float, nullable=False, default=15.0)
    tasa_max_ent: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    tasa_maxima_actual_ent: Mapped[float] = mapped_column(Float, nullable=False, default=22.0)
    ticket_promedio: Mapped[float] = mapped_column(Float, nullable=False, default=15000.0)
    antiguedad_sf: Mapped[float] = mapped_column(Float, nullable=False, default=60.0)
    fuga_comp_1m: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    riesgo_fuga_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pg_rat_tasa_max_grp: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    genero: Mapped[str | None] = mapped_column(String(16), nullable=True)
    edad: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shap_top5_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    data_source: Mapped[str] = mapped_column(String(16), nullable=False, default="real")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    risk_eval: Mapped["RiskEvaluation | None"] = relationship(
        back_populates="client", uselist=False, cascade="all, delete-orphan"
    )


class RiskEvaluation(Base):
    __tablename__ = "risk_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("client_predictions.id", ondelete="CASCADE"), unique=True)
    veredicto: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    razon_gate: Mapped[str] = mapped_column(Text, nullable=False)
    area_destino: Mapped[str] = mapped_column(String(64), nullable=False)
    tribu_producto: Mapped[str] = mapped_column(String(64), nullable=False)
    pasa_gate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    salud_crediticia_score: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    score_etiqueta: Mapped[str] = mapped_column(String(128), nullable=False)
    ev_esperado: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    client: Mapped["ClientPrediction"] = relationship(back_populates="risk_eval")


class AgentInteractionLog(Base):
    __tablename__ = "agent_interaction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    id_registro: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(64), nullable=False)
    tools_called_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    veredicto: Mapped[str | None] = mapped_column(String(64), nullable=True)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ModelRegistryState(Base):
    __tablename__ = "model_registry_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    active_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="baseline_mvp")
    features_count: Mapped[int] = mapped_column(Integer, nullable=False, default=47)
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="mvp_baseline_v2")
    weights_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
