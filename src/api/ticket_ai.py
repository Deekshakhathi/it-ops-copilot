"""Grounded Ticket AI and similar-ticket endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.copilot import llm
from src.copilot.ticket_ai import (
    SimilarRequest,
    TicketAIGenerationError,
    TicketAIRequest,
    TicketTask,
    explain_similar_query,
    generate_ticket_ai,
    retrieve_similar_tickets,
)
from src.database.db import SessionLocal
from src.models.ticket import Ticket

router = APIRouter(tags=["Ticket AI"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _ticket_or_404(ticket_id: str, db: Session) -> Ticket:
    ticket = db.query(Ticket).filter(Ticket.ticket_id == ticket_id.upper()).first()
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


def _run_ticket_task(
    ticket_id: str,
    task: TicketTask,
    payload: TicketAIRequest,
    db: Session,
) -> dict[str, Any]:
    ticket = _ticket_or_404(ticket_id, db)
    try:
        result = generate_ticket_ai(
            ticket,
            task,
            filters=payload,
            top_k=payload.top_k,
            session=db,
        )
    except TicketAIGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except llm.LLMCallFailed as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc
    return result


@router.post("/api/tickets/{ticket_id}/summary")
def summarize_ticket(
    ticket_id: str,
    payload: TicketAIRequest = TicketAIRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Summarize a ticket using its record and retrieved context."""
    return _run_ticket_task(ticket_id, "summary", payload, db)


@router.post("/api/tickets/{ticket_id}/suggest-resolution")
def suggest_resolution(
    ticket_id: str,
    payload: TicketAIRequest = TicketAIRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Draft resolution notes grounded in similar ticket resolutions."""
    return _run_ticket_task(ticket_id, "suggest_resolution", payload, db)


@router.post("/api/tickets/{ticket_id}/suggest-triage")
def suggest_triage(
    ticket_id: str,
    payload: TicketAIRequest = TicketAIRequest(),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Suggest category and priority constrained to existing enum values."""
    return _run_ticket_task(ticket_id, "suggest_triage", payload, db)


@router.post("/api/rag/similar")
def similar_tickets(
    payload: SimilarRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Find similar historical tickets for a free-text query."""
    try:
        results = retrieve_similar_tickets(
            payload.query,
            top_k=payload.top_k,
            filters=payload,
            session=db,
        )
        return explain_similar_query(payload.query, results)
    except llm.LLMCallFailed as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc
