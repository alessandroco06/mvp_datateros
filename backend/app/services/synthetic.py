"""Reproducible synthetic dataset generator (DATA_MODE=synthetic) for CRED."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from app.config import settings
from app.services.model_adapter import normalize_columns


def generate_synthetic_clients(
    n_rows: int = 240,
    seed: int = 42,
    sample_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate synthetic portfolio rows grounded in sample_input.csv schema + 5 showcase clients."""
    rng = np.random.default_rng(seed)
    s_path = Path(sample_path or settings.sample_input_path)
    if s_path.exists():
        base = normalize_columns(pd.read_csv(s_path, na_values=["NA", ""]))
    else:
        raise FileNotFoundError(f"No se encontró sample_input.csv en {s_path}")

    idx = rng.integers(0, len(base), size=n_rows)
    df = base.iloc[idx].reset_index(drop=True)
    df["ID_REGISTRO"] = [f"SYN_{800001 + i}" for i in range(n_rows)]
    df["FECHA"] = "2025-09-30"

    for col in ["SALDO_VIGENTE", "SALCAP_TOT_RCC", "INGRESO", "MTOUSO_TARJETA_RCC", "TICKET_PROMEDIO_DESEM_ENT_ULTTOTAL"]:
        if col in df.columns:
            scale = rng.uniform(0.70, 1.40, size=n_rows)
            df[col] = (pd.to_numeric(df[col], errors="coerce").fillna(0.0) * scale).round(2)

    df["SOW_ENT"] = np.clip(
        pd.to_numeric(df["SOW_ENT"], errors="coerce").fillna(50.0) + rng.normal(0, 18, size=n_rows),
        2.0,
        100.0,
    ).round(2)
    df["EDAD"] = np.clip(
        pd.to_numeric(df["EDAD"], errors="coerce").fillna(39) + rng.integers(-8, 9, size=n_rows),
        21,
        74,
    ).astype(int)

    sbs_choices = ["0.NORMAL", "1.CPP", "2.DEFICIENTE", "3.DUDOSO", "4.EN PERDIDA", None]
    sbs_probs = [0.68, 0.15, 0.08, 0.04, 0.03, 0.02]
    df["PEOR_CALIFICACION_RCC_ULT12M"] = rng.choice(sbs_choices, size=n_rows, p=sbs_probs)

    atraso = np.zeros(n_rows, dtype=int)
    for i, sbs in enumerate(df["PEOR_CALIFICACION_RCC_ULT12M"]):
        if sbs == "0.NORMAL":
            atraso[i] = int(rng.choice([0, 0, 0, 4, 7, 14], p=[0.60, 0.15, 0.10, 0.05, 0.05, 0.05]))
        elif sbs == "1.CPP":
            atraso[i] = int(rng.integers(9, 28))
        elif sbs == "2.DEFICIENTE":
            atraso[i] = int(rng.integers(32, 65))
        elif sbs == "3.DUDOSO":
            atraso[i] = int(rng.integers(66, 115))
        elif sbs == "4.EN PERDIDA":
            atraso[i] = int(rng.integers(120, 210))
        else:
            atraso[i] = 0
    df["PEOR_ATRASO_RCC"] = atraso

    # 5 deterministic showcase clients
    hi = base.iloc[11].copy()
    lo = base.iloc[4].copy()

    c1 = hi.copy()
    c1["ID_REGISTRO"] = "DEMO_01_MANTENER"
    c1["FECHA"] = "2025-09-30"
    c1["PEOR_CALIFICACION_RCC_ULT12M"] = "0.NORMAL"
    c1["PEOR_ATRASO_RCC"] = 0
    c1["SOW_ENT"] = 38.0

    c2 = hi.copy()
    c2["ID_REGISTRO"] = "DEMO_02_CAUTELA"
    c2["FECHA"] = "2025-09-30"
    c2["PEOR_CALIFICACION_RCC_ULT12M"] = "1.CPP"
    c2["PEOR_ATRASO_RCC"] = 18
    c2["SOW_ENT"] = 52.0

    c3 = hi.copy()
    c3["ID_REGISTRO"] = "DEMO_03_DEJAR_IR"
    c3["FECHA"] = "2025-09-30"
    c3["PEOR_CALIFICACION_RCC_ULT12M"] = "2.DEFICIENTE"
    c3["PEOR_ATRASO_RCC"] = 48
    c3["SOW_ENT"] = 30.0

    c4 = lo.copy()
    c4["ID_REGISTRO"] = "DEMO_04_TRIBUS"
    c4["FECHA"] = "2025-09-30"
    c4["PEOR_CALIFICACION_RCC_ULT12M"] = "0.NORMAL"
    c4["PEOR_ATRASO_RCC"] = 0
    c4["SALCAP_TOT_RCC"] = 32000.0
    c4["SALDO_VIGENTE"] = 18000.0
    c4["SOW_ENT"] = 42.0

    c5 = hi.copy()
    c5["ID_REGISTRO"] = "DEMO_05_SIN_SBS"
    c5["FECHA"] = "2025-09-30"
    c5["PEOR_CALIFICACION_RCC_ULT12M"] = None
    c5["PEOR_ATRASO_RCC"] = 0
    c5["SOW_ENT"] = 48.0

    showcase = pd.DataFrame([c1, c2, c3, c4, c5])
    return pd.concat([showcase, df], ignore_index=True)
