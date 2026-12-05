"""Application settings for CRED backend (Supabase Postgres + ModelAdapter)."""
from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CRED — Data League 2026 (Datateros)"
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'cred_local.db').as_posix()}"
    data_mode: str = "real"
    model_mode: str = "baseline_mvp"
    baseline_model_path: str = str(REPO_ROOT / "mvp_modelo_cred_v2" / "modelo_mvp_baseline.joblib")
    sample_input_path: str = str(REPO_ROOT / "mvp_modelo_cred_v2" / "sample_input.csv")
    prod_model_path: str = str(REPO_ROOT / "modelos" / "modelo_cred_completo.joblib")
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def normalized_database_url(self) -> str:
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://") :]
        # Force psycopg2 driver (SQLAlchemy 2.1 defaults postgresql:// to psycopg v3)
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://") :]
        if url.startswith("postgresql+psycopg2://") and "sslmode=" not in url and "localhost" not in url and "127.0.0.1" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}sslmode=require"
        return url

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


settings = Settings()
