"""Analista Virtual interactive agent endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import AgentChatIn, AgentChatOut
from app.services.agent_service import QUICK_QUESTIONS, answer_agent_query


router = APIRouter(prefix="/api/agent", tags=["Analista Virtual"])


@router.get("/quick-questions")
def list_quick_questions():
    return {"questions": QUICK_QUESTIONS}


@router.post("/chat", response_model=AgentChatOut)
def chat_with_agent(payload: AgentChatIn, db: Session = Depends(get_db)):
    return answer_agent_query(db, question=payload.question, id_registro=payload.id_registro)
