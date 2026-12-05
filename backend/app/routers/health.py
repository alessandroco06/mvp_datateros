"""Health and ModelAdapter hot-swap endpoints."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ModelRegistryState
from app.schemas import ModelStatusOut, ModelSwapIn
from app.services.model_adapter import model_service


router = APIRouter(tags=["Health & Model"])


@router.get("/api/health")
def health_check(db: Session = Depends(get_db)):
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "db_ok": db_ok,
        "warmed_up": model_service.warmed_up,
        "model_status": model_service.get_status(),
    }


@router.get("/api/model/status", response_model=ModelStatusOut)
def get_model_status():
    return model_service.get_status()


@router.post("/api/model/swap", response_model=ModelStatusOut)
def swap_model(payload: ModelSwapIn, db: Session = Depends(get_db)):
    try:
        status = model_service.swap_mode(payload.target_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db.query(ModelRegistryState).delete()
    db.add(
        ModelRegistryState(
            active_mode=status["active_mode"],
            features_count=status["features_count"],
            version=status["version"],
            weights_json=json.dumps(status["weights"]),
            updated_at=datetime.now(timezone.utc),
        )
    )
    db.commit()
    return status
