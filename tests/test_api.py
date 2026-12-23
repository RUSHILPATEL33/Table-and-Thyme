import copy
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import backend.api as api
import main


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = iter(responses)

    def invoke(self, _prompt):
        return SimpleNamespace(content=json.dumps(next(self.responses)))


def valid_order(dish, quantity):
    return {
        "is_food_order": True,
        "dish": dish,
        "quantity": quantity,
    }


def invalid_order():
    return {
        "is_food_order": False,
        "dish": None,
        "quantity": None,
    }


@pytest.fixture
def client():
    api._sessions.clear()
    with TestClient(api.app) as test_client:
        yield test_client
    api._sessions.clear()


@pytest.fixture
def inventory(monkeypatch):
    test_menu = copy.deepcopy(main.menu)
    monkeypatch.setattr(main, "menu", test_menu)
    return test_menu


def install_llm(monkeypatch, responses):
    llm = ScriptedLLM(responses)
    monkeypatch.setattr(main, "llm", llm)
    return llm


def set_random_outcomes(monkeypatch, values):
    outcomes = iter(values)
    calls = []

    def random_value():
        value = next(outcomes)
        calls.append(value)
        return value

    monkeypatch.setattr(main.random, "random", random_value)
    return calls


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_menu_returns_current_menu_and_stock(client, inventory):
    response = client.get("/menu")

    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {"dish": "pizza", "price": 250, "available": 5},
            {"dish": "burger", "price": 150, "available": 3},
            {"dish": "pasta", "price": 100, "available": 2},
            {"dish": "sandwich", "price": 120, "available": 1},
        ]
    }


def test_chat_runs_existing_graph_and_returns_order_and_bill(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 2)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    response = client.post("/chat", json={"message": "I want 2 pizzas"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "COMPLETED"
    assert body["final_result"] == "COMPLETED"
    assert body["order"]["dish"] == "pizza"
    assert body["order"]["quantity"] == 2
    assert body["total"] == 500
    assert body["conversation_id"]
    assert any("order of 2 pizza(es) is complete" in text for text in body["responses"])
    assert inventory["pizza"]["available"] == 3


def test_partial_confirmation_pauses_then_resumes_same_graph_session(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 10)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    first = client.post("/chat", json={"message": "I want 10 pizzas"})
    first_body = first.json()

    assert first.status_code == 200
    assert first_body["status"] == "AWAITING_CONFIRMATION"
    assert first_body["awaiting_input"] == "partial_confirmation"
    assert first_body["available_quantity"] == "5"
    assert inventory["pizza"]["available"] == 5
    assert any("only 5 pizza(es)" in text for text in first_body["responses"])

    second = client.post(
        "/chat",
        json={
            "conversation_id": first_body["conversation_id"],
            "message": "yes",
        },
    )
    second_body = second.json()

    assert second.status_code == 200
    assert second_body["status"] == "COMPLETED"
    assert second_body["order"]["quantity"] == 5
    assert second_body["total"] == 1250
    assert second_body["final_result"] == "COMPLETED"
    assert inventory["pizza"]["available"] == 0


def test_rejecting_partial_order_keeps_stock_and_allows_replacement(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 10), valid_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    first = client.post("/chat", json={"message": "I want 10 pizzas"}).json()
    rejected = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "no",
        },
    ).json()

    assert rejected["conversation_id"] == first["conversation_id"]
    assert rejected["status"] == "AWAITING_ORDER"
    assert rejected["awaiting_input"] == "order"
    assert api._sessions[first["conversation_id"]]["order_retry_attempts"] == 2
    assert inventory["pizza"]["available"] == 5

    completed = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "one burger",
        },
    ).json()

    assert completed["conversation_id"] == first["conversation_id"]
    assert completed["status"] == "COMPLETED"
    assert completed["order"]["dish"] == "burger"
    assert inventory["pizza"]["available"] == 5
    assert inventory["burger"]["available"] == 2


def test_partial_acceptance_rechecks_stock_before_placing_order(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 10)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    first = client.post("/chat", json={"message": "I want 10 pizzas"}).json()
    inventory["pizza"]["available"] = 2

    second = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "yes",
        },
    ).json()

    assert second["status"] == "AWAITING_CONFIRMATION"
    assert second["awaiting_input"] == "partial_confirmation"
    assert second["available_quantity"] == "2"
    assert inventory["pizza"]["available"] == 2
    assert "cooked_order" not in api._sessions[first["conversation_id"]]
    assert any("stock has changed" in text for text in second["responses"])

    third = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "yes",
        },
    ).json()

    assert third["status"] == "COMPLETED"
    assert third["order"]["quantity"] == 2
    assert inventory["pizza"]["available"] == 0


def test_failed_order_placement_never_reaches_cooking(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("burger", 1)])
    cook_calls = []
    monkeypatch.setattr(
        main,
        "take_order",
        lambda _dish, _quantity: {
            "success": False,
            "message": "Order placement failed.",
        },
    )
    monkeypatch.setattr(
        main,
        "cook",
        lambda order: cook_calls.append(order)
        or {"success": False, "message": "Invalid order."},
    )

    response = client.post("/chat", json={"message": "I want 1 burger"})

    assert response.status_code == 200
    body = response.json()
    state = api._sessions[body["conversation_id"]]
    assert cook_calls == []
    assert body["status"] == "AWAITING_ORDER"
    assert state["order"]["success"] is False
    assert "cooked_order" not in state
    assert inventory["burger"]["available"] == 3


def test_partial_acceptance_after_stock_sells_out_does_not_cook(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 10)])

    first = client.post("/chat", json={"message": "I want 10 pizzas"}).json()
    inventory["pizza"]["available"] = 0

    second = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "yes",
        },
    ).json()

    state = api._sessions[first["conversation_id"]]
    assert second["status"] == "AWAITING_ORDER"
    assert second["awaiting_input"] == "order"
    assert state["order"]["success"] is False
    assert "cooked_order" not in state
    assert inventory["pizza"]["available"] == 0


def test_chat_retries_cooking_then_completes_order(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.1, 0.9, 0.9])

    response = client.post("/chat", json={"message": "I want one burger"})

    assert response.status_code == 200
    body = response.json()
    state = api._sessions[body["conversation_id"]]
    assert body["status"] == "COMPLETED"
    assert body["final_result"] == "COMPLETED"
    assert state["cook_retry_attempts"] == 1
    assert state["serve_retry_attempts"] == 2
    assert any("Cooking failed" in text for text in body["responses"])
    assert any("Retrying the kitchen step" in text for text in body["responses"])
    assert inventory["burger"]["available"] == 2


def test_chat_retries_serving_with_recook_then_completes_order(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.1, 0.9, 0.9])

    response = client.post("/chat", json={"message": "I want one burger"})

    assert response.status_code == 200
    body = response.json()
    state = api._sessions[body["conversation_id"]]
    assert body["status"] == "COMPLETED"
    assert state["cook_retry_attempts"] == 1
    assert state["serve_retry_attempts"] == 1
    assert any("Serving failed" in text for text in body["responses"])
    assert any("Retrying service" in text for text in body["responses"])
    assert inventory["burger"]["available"] == 2


def test_chat_apologizes_after_cook_retries_are_exhausted(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.1, 0.1, 0.1])

    response = client.post("/chat", json={"message": "I want one burger"})

    assert response.status_code == 200
    body = response.json()
    state = api._sessions[body["conversation_id"]]
    assert body["status"] == "FAILED"
    assert body["final_result"] == "FAILED"
    assert state["cook_retry_attempts"] == 0
    assert state["serve_retry_attempts"] == 2
    assert "served_order" not in state
    assert inventory["burger"]["available"] == 2
    assert any("couldn’t complete your burger order" in text for text in body["responses"])


def test_chat_apologizes_after_initial_serve_and_two_retries_fail(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("burger", 1)])
    random_calls = set_random_outcomes(
        monkeypatch, [0.9, 0.1, 0.9, 0.1, 0.9, 0.1]
    )

    response = client.post("/chat", json={"message": "I want one burger"})

    assert response.status_code == 200
    body = response.json()
    state = api._sessions[body["conversation_id"]]
    assert body["status"] == "FAILED"
    assert body["final_result"] == "FAILED"
    assert state["serve_retry_attempts"] == 0
    assert state["cook_retry_attempts"] == 0
    assert len(random_calls) == 6
    assert inventory["burger"]["available"] == 2
    assert any("couldn’t complete your burger order" in text for text in body["responses"])


def test_unclear_partial_reply_keeps_conversation_waiting_for_confirmation(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [valid_order("pizza", 10)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    first = client.post("/chat", json={"message": "I want 10 pizzas"}).json()
    unclear = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "maybe",
        },
    ).json()

    state = api._sessions[first["conversation_id"]]
    assert unclear["conversation_id"] == first["conversation_id"]
    assert unclear["status"] == "AWAITING_CONFIRMATION"
    assert unclear["awaiting_input"] == "partial_confirmation"
    assert state["order_retry_attempts"] == 3
    assert inventory["pizza"]["available"] == 5
    assert any("please answer yes or no" in text.lower() for text in unclear["responses"])

    accepted = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "yes",
        },
    ).json()

    assert accepted["conversation_id"] == first["conversation_id"]
    assert accepted["status"] == "COMPLETED"
    assert inventory["pizza"]["available"] == 0


def test_invalid_order_pauses_for_new_order_then_resumes_graph(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [invalid_order(), valid_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    first = client.post("/chat", json={"message": "Tell me a joke"})
    first_body = first.json()

    assert first.status_code == 200
    assert first_body["status"] == "AWAITING_ORDER"
    assert first_body["awaiting_input"] == "order"
    assert any("food-ordering assistant" in text for text in first_body["responses"])

    second = client.post(
        "/chat",
        json={
            "conversation_id": first_body["conversation_id"],
            "message": "one burger",
        },
    )
    second_body = second.json()

    assert second.status_code == 200
    assert second_body["status"] == "COMPLETED"
    assert second_body["order"]["dish"] == "burger"
    assert second_body["total"] == 150
    assert inventory["burger"]["available"] == 2


def test_chat_order_retries_exhaust_and_leave_inventory_unchanged(
    client, monkeypatch, inventory
):
    install_llm(monkeypatch, [invalid_order(), invalid_order(), invalid_order()])

    first = client.post("/chat", json={"message": "Tell me a joke"}).json()
    second = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "Tell me a joke",
        },
    ).json()
    third = client.post(
        "/chat",
        json={
            "conversation_id": first["conversation_id"],
            "message": "Tell me a joke",
        },
    ).json()

    state = api._sessions[first["conversation_id"]]
    assert (
        first["conversation_id"]
        == second["conversation_id"]
        == third["conversation_id"]
    )
    assert second["status"] == "AWAITING_ORDER"
    assert third["status"] == "FAILED"
    assert third["final_result"] == "FAILED"
    assert state["order_retry_attempts"] == 0
    assert inventory["pizza"]["available"] == 5
    assert inventory["burger"]["available"] == 3


def test_unknown_conversation_returns_not_found(client):
    response = client.post(
        "/chat",
        json={"conversation_id": "not-a-session", "message": "2 pizzas"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found."


def test_blank_chat_message_returns_validation_error(client):
    response = client.post("/chat", json={"message": "   "})

    assert response.status_code == 422
    assert response.json()["detail"] == "Message must not be blank."


def test_invalid_llm_json_returns_clean_upstream_error(client, monkeypatch, inventory):
    malformed_llm = SimpleNamespace(
        invoke=lambda _prompt: SimpleNamespace(content="invalid JSON")
    )
    monkeypatch.setattr(main, "llm", malformed_llm)

    response = client.post("/chat", json={"message": "I want 2 pizzas"})

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The language model returned an invalid order response."
    }
    assert inventory["pizza"]["available"] == 5


def test_cors_preflight_allows_local_react_origin(client):
    response = client.options(
        "/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
