"""Initial CRED schema for Supabase Postgres / SQLite.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-05
"""
from alembic import op
import sqlalchemy as sa


revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "client_predictions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("id_registro", sa.String(length=64), nullable=False),
        sa.Column("fecha", sa.String(length=32), nullable=False),
        sa.Column("prob_target", sa.Float(), nullable=False),
        sa.Column("prioridad", sa.String(length=16), nullable=False),
        sa.Column("decile", sa.Integer(), nullable=False),
        sa.Column("model_mode", sa.String(length=32), nullable=False),
        sa.Column("peor_calificacion_rcc_ult12m", sa.String(length=32), nullable=True),
        sa.Column("sbs_categoria", sa.String(length=32), nullable=False),
        sa.Column("peor_atraso_rcc", sa.Float(), nullable=False),
        sa.Column("apalancamiento_rcc", sa.Float(), nullable=False),
        sa.Column("uso_tc_vs_ingreso", sa.Float(), nullable=False),
        sa.Column("sow_ent", sa.Float(), nullable=False),
        sa.Column("salcap_tot_rcc", sa.Float(), nullable=False),
        sa.Column("saldo_vigente", sa.Float(), nullable=False),
        sa.Column("deuda_competencia", sa.Float(), nullable=False),
        sa.Column("ingreso", sa.Float(), nullable=False),
        sa.Column("tasa_min_ent", sa.Float(), nullable=False),
        sa.Column("tasa_max_ent", sa.Float(), nullable=False),
        sa.Column("tasa_maxima_actual_ent", sa.Float(), nullable=False),
        sa.Column("ticket_promedio", sa.Float(), nullable=False),
        sa.Column("antiguedad_sf", sa.Float(), nullable=False),
        sa.Column("fuga_comp_1m", sa.Integer(), nullable=False),
        sa.Column("riesgo_fuga_score", sa.Float(), nullable=False),
        sa.Column("pg_rat_tasa_max_grp", sa.Float(), nullable=False),
        sa.Column("genero", sa.String(length=16), nullable=True),
        sa.Column("edad", sa.Integer(), nullable=True),
        sa.Column("shap_top5_json", sa.Text(), nullable=False),
        sa.Column("data_source", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id_registro"),
    )
    op.create_index("ix_client_predictions_id_registro", "client_predictions", ["id_registro"], unique=True)

    op.create_table(
        "risk_evaluations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("veredicto", sa.String(length=64), nullable=False),
        sa.Column("razon_gate", sa.Text(), nullable=False),
        sa.Column("area_destino", sa.String(length=64), nullable=False),
        sa.Column("tribu_producto", sa.String(length=64), nullable=False),
        sa.Column("pasa_gate", sa.Boolean(), nullable=False),
        sa.Column("salud_crediticia_score", sa.Float(), nullable=False),
        sa.Column("score_etiqueta", sa.String(length=128), nullable=False),
        sa.Column("ev_esperado", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["client_id"], ["client_predictions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("client_id"),
    )
    op.create_index("ix_risk_evaluations_veredicto", "risk_evaluations", ["veredicto"], unique=False)

    op.create_table(
        "agent_interaction_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("id_registro", sa.String(length=64), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=64), nullable=False),
        sa.Column("tools_called_json", sa.Text(), nullable=False),
        sa.Column("veredicto", sa.String(length=64), nullable=True),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "model_registry_state",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("active_mode", sa.String(length=32), nullable=False),
        sa.Column("features_count", sa.Integer(), nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("weights_json", sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    op.drop_table("model_registry_state")
    op.drop_table("agent_interaction_logs")
    op.drop_index("ix_risk_evaluations_veredicto", table_name="risk_evaluations")
    op.drop_table("risk_evaluations")
    op.drop_index("ix_client_predictions_id_registro", table_name="client_predictions")
    op.drop_table("client_predictions")
