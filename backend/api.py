
import json
from threading import Lock
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import APIError
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

import main as agent

app = FastAPI(title="Restaurant AI Agent API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://table-and-thyme-nine.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_sessions: dict[str, dict[str, Any]] = {}
_session_lock = Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class MenuItem(BaseModel):
    dish: str
    price: int
    available: int


class MenuResponse(BaseModel):
    items: list[MenuItem]


class ChatResponse(BaseModel):
    conversation_id: str
    responses: list[str]
    status: str
    awaiting_input: str | None = None
    order: dict[str, Any] | None = None
    available_quantity: str | None = None
    total: int | None = None
    final_result: str | None = None


def _new_state(message: str, previous_messages=None) -> dict[str, Any]:
    messages = list(previous_messages or [])
    messages.append(HumanMessage(content=message))

    return {
        "customer_input": message,
        "messages": messages,
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "status": "PENDING",
        "final_result": "",
        "input_mode": "api",
        "awaiting_input": None,
        "pending_input": None,
        "resume_node": None,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/menu", response_model=MenuResponse)
def get_menu() -> MenuResponse:
    with _session_lock:
        items = [
            MenuItem(
                dish=dish,
                price=data["price"],
                available=data["available"],
            )
            for dish, data in agent.menu.items()
        ]

    return MenuResponse(items=items)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=422,
            detail="Message must not be blank.",
        )

    conversation_id = request.conversation_id or str(uuid4())

    with _session_lock:
        existing_state = _sessions.get(conversation_id)

        if existing_state is None:
            if request.conversation_id is not None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found.",
                )

            state = _new_state(message)
            message_start = len(state["messages"])

        elif existing_state.get("final_result") in {
            "COMPLETED",
            "FAILED",
        }:
            state = _new_state(
                message,
                existing_state["messages"],
            )
            message_start = len(existing_state["messages"])

        else:
            state = dict(existing_state)
            message_start = len(state["messages"])

            awaiting_input = state.get("awaiting_input")

            if awaiting_input == "partial_confirmation":
                state["pending_input"] = message
                state["resume_node"] = "partial_order"
                state["awaiting_input"] = None

            elif awaiting_input == "order":
                state["customer_input"] = message
                state["messages"] = [
                    *state["messages"],
                    HumanMessage(content=message),
                ]
                state["resume_node"] = "understand_order"
                state["awaiting_input"] = None

            else:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "This conversation is not waiting "
                        "for a customer response."
                    ),
                )

        try:
            result = agent.app.invoke(state)

        except json.JSONDecodeError as error:
            raise HTTPException(
                status_code=502,
                detail=(
                    "The language model returned an invalid "
                    "order response."
                ),
            ) from error

        except APIError as error:
            raise HTTPException(
                status_code=502,
                detail=(
                    "The language model service could not "
                    "process the request."
                ),
            ) from error

        _sessions[conversation_id] = result

    new_messages = result["messages"][message_start:]

    responses = [
        item.content
        for item in new_messages
        if isinstance(item, AIMessage)
    ]

    order = result.get("order")

    if not isinstance(order, dict) or not order.get("success"):
        order = None

    return ChatResponse(
        conversation_id=conversation_id,
        responses=responses,
        status=result.get("status", "UNKNOWN"),
        awaiting_input=result.get("awaiting_input"),
        order=order,
        available_quantity=result.get("available_quantity"),
        total=order.get("total") if order else None,
        final_result=result.get("final_result") or None,
    )
