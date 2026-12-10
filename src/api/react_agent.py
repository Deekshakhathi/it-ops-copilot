"""ReAct chat API, kept separate from the legacy copilot chat contract."""

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.copilot import guardrails
from src.copilot.react_agent import ToolCall, chat, clear_session

router = APIRouter(tags=["Agent"])


class AgentChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    message: str = Field(min_length=1, max_length=2000)


class AgentChatResponse(BaseModel):
    answer: str
    cited_ticket_ids: list[str]
    tool_calls: list[ToolCall]
    mode: str


@router.post("/agent/chat", response_model=AgentChatResponse)
@router.post("/api/agent/chat", response_model=AgentChatResponse)
def agent_chat(payload: AgentChatRequest) -> AgentChatResponse:
    try:
        guardrails.check_session_rate_limit(payload.session_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    result = chat(payload.session_id, payload.message)
    return AgentChatResponse(
        answer=result.answer,
        cited_ticket_ids=result.cited_ticket_ids,
        tool_calls=result.tool_calls,
        mode=result.mode,
    )


@router.delete("/agent/chat/{session_id}")
@router.delete("/api/agent/chat/{session_id}")
def clear_agent_chat(session_id: str) -> dict[str, Any]:
    clear_session(session_id)
    guardrails.clear_session_rate_limit(session_id)
    return {"cleared": True}
