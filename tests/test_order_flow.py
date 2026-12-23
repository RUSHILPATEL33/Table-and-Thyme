import copy
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import main


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=json.dumps(next(self.responses)))


def food_order(dish, quantity):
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


def state_for(customer_input):
    return {
        "customer_input": customer_input,
        "messages": [HumanMessage(content=customer_input)],
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "status": "PENDING",
        "final_result": "",
    }


@pytest.fixture
def inventory(monkeypatch):
    test_menu = copy.deepcopy(main.menu)
    monkeypatch.setattr(main, "menu", test_menu)
    return test_menu


@pytest.fixture
def install_llm(monkeypatch):
    def install(responses):
        llm = ScriptedLLM(responses)
        monkeypatch.setattr(main, "llm", llm)
        return llm

    return install


def set_random_outcomes(monkeypatch, values):
    outcomes = iter(values)
    calls = []

    def random_value():
        value = next(outcomes)
        calls.append(value)
        return value

    monkeypatch.setattr(main.random, "random", random_value)
    return calls


def assistant_text(result):
    return [
        message.content
        for message in result["messages"]
        if isinstance(message, AIMessage)
    ]


def no_interaction(prompt):
    pytest.fail(f"Unexpected interactive prompt: {prompt}")


def test_valid_order_of_two_pizzas_completes_and_updates_inventory(
    monkeypatch, inventory, install_llm
):
    llm = install_llm([food_order("pizza", 2)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("I want 2 pizzas"))

    assert result["status"] == "COMPLETED"
    assert result["final_result"] == "COMPLETED"
    assert result["order"] == {
        "success": True,
        "dish": "pizza",
        "quantity": 2,
        "price": 250,
        "total": 500,
    }
    assert result["available_quantity"] == "5"
    assert inventory["pizza"]["available"] == 3
    assert result["order_retry_attempts"] == 3
    assert result["cook_retry_attempts"] == 2
    assert result["serve_retry_attempts"] == 2
    assert any("order of 2 pizza(es) is complete" in text for text in assistant_text(result))
    assert "I want 2 pizzas" in llm.prompts[0]


def test_order_exceeding_stock_offers_partial_quantity_and_accepts_yes(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("pizza", 10)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])

    def accept_partial(prompt):
        assert "yes/no" in prompt
        assert inventory["pizza"]["available"] == 5
        return "yes"

    monkeypatch.setattr("builtins.input", accept_partial)
    result = main.app.invoke(state_for("I want 10 pizzas"))

    assert result["status"] == "COMPLETED"
    assert result["quantity"] == 5
    assert result["available_quantity"] == "5"
    assert result["order"]["quantity"] == 5
    assert inventory["pizza"]["available"] == 0
    assert any("only 5 pizza(es)" in text for text in assistant_text(result))


def test_rejecting_partial_order_does_not_reserve_stock_and_allows_new_order(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("pizza", 10), food_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])
    prompts = iter(["no", "I want 1 burger"])

    def respond_to_prompts(_prompt):
        return next(prompts)

    monkeypatch.setattr("builtins.input", respond_to_prompts)
    result = main.app.invoke(state_for("I want 10 pizzas"))

    assert result["status"] == "COMPLETED"
    assert result["dish"] == "burger"
    assert result["order_retry_attempts"] == 2
    assert inventory["pizza"]["available"] == 5
    assert inventory["burger"]["available"] == 2
    assert any("place a different order" in text for text in assistant_text(result))


def test_general_question_is_declined_and_order_retries_exhaust(
    monkeypatch, inventory, install_llm
):
    install_llm([invalid_order(), invalid_order(), invalid_order()])
    prompts = iter(["Tell me a joke", "Tell me a joke"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    result = main.app.invoke(state_for("Tell me a joke"))

    assert result["status"] == "FAILED"
    assert result["final_result"] == "FAILED"
    assert result["order_retry_attempts"] == 0
    assert inventory == {
        "pizza": {"price": 250, "available": 5},
        "burger": {"price": 150, "available": 3},
        "pasta": {"price": 100, "available": 2},
        "sandwich": {"price": 120, "available": 1},
    }
    assert sum("food-ordering assistant" in text for text in assistant_text(result)) == 3


def test_unknown_food_item_reports_zero_stock_without_inventory_change(
    monkeypatch, inventory, install_llm
):
    install_llm(
        [
            food_order("sushi", 2),
            food_order("sushi", 2),
            food_order("sushi", 2),
        ]
    )
    prompts = iter(["2 sushi", "2 sushi"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    result = main.app.invoke(state_for("2 sushi"))

    assert result["status"] == "FAILED"
    assert result["available_quantity"] == "0"
    assert result["order_retry_attempts"] == 0
    assert inventory == {
        "pizza": {"price": 250, "available": 5},
        "burger": {"price": 150, "available": 3},
        "pasta": {"price": 100, "available": 2},
        "sandwich": {"price": 120, "available": 1},
    }
    assert sum("not available" in text for text in assistant_text(result)) == 3


def test_missing_quantity_is_rejected_before_a_later_valid_order(
    monkeypatch, inventory, install_llm
):
    install_llm([invalid_order(), food_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])
    monkeypatch.setattr("builtins.input", lambda _prompt: "one burger")

    result = main.app.invoke(state_for("I want pizza"))

    assert result["status"] == "COMPLETED"
    assert result["order_retry_attempts"] == 2
    assert inventory["pizza"]["available"] == 5
    assert inventory["burger"]["available"] == 2
    assert any("include its quantity" in text for text in assistant_text(result))


def test_missing_dish_is_rejected_without_changing_inventory(
    monkeypatch, inventory, install_llm
):
    install_llm([invalid_order(), invalid_order(), invalid_order()])
    prompts = iter(["I want 3 items", "I want 3 items"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    result = main.app.invoke(state_for("I want 3 items"))

    assert result["status"] == "FAILED"
    assert result["order_retry_attempts"] == 0
    assert inventory["pizza"]["available"] == 5
    assert inventory["burger"]["available"] == 3
    assert "order" not in result


def test_natural_language_sandwich_order_uses_mocked_extraction(
    monkeypatch, inventory, install_llm
):
    llm = install_llm([food_order("sandwich", 3)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")

    result = main.app.invoke(
        state_for("Could you please get me three sandwiches?")
    )

    assert result["status"] == "COMPLETED"
    assert result["dish"] == "sandwich"
    assert result["quantity"] == 1
    assert result["available_quantity"] == "1"
    assert inventory["sandwich"]["available"] == 0
    assert "Could you please get me three sandwiches?" in llm.prompts[0]


def test_multiple_dish_request_only_processes_the_dish_returned_by_llm(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("pizza", 2)])
    set_random_outcomes(monkeypatch, [0.9, 0.9])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("I want 2 pizzas and 1 burger"))

    assert result["status"] == "COMPLETED"
    assert result["order"]["dish"] == "pizza"
    assert result["order"]["quantity"] == 2
    assert inventory["pizza"]["available"] == 3
    assert inventory["burger"]["available"] == 3


def test_cooking_failure_retries_and_then_succeeds(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.1, 0.9, 0.9])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("one burger"))

    assert result["status"] == "COMPLETED"
    assert result["cook_retry_attempts"] == 1
    assert result["serve_retry_attempts"] == 2
    assert result["cooked_order"]["success"] is True
    assert any("Cooking failed" in text for text in assistant_text(result))
    assert any("Retrying the kitchen step" in text for text in assistant_text(result))


def test_serving_failure_recooks_and_then_serves_successfully(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.9, 0.1, 0.9, 0.9])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("one burger"))

    assert result["status"] == "COMPLETED"
    assert result["cook_retry_attempts"] == 1
    assert result["serve_retry_attempts"] == 1
    assert result["served_order"]["success"] is True
    assert any("Serving failed" in text for text in assistant_text(result))


def test_cook_retry_limit_exhaustion_fails_without_serving(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("burger", 1)])
    set_random_outcomes(monkeypatch, [0.1, 0.1, 0.1])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("one burger"))

    assert result["status"] == "FAILED"
    assert result["final_result"] == "FAILED"
    assert result["cook_retry_attempts"] == 0
    assert result["serve_retry_attempts"] == 2
    assert "served_order" not in result
    assert inventory["burger"]["available"] == 2
    assert any("couldn’t complete your burger order" in text for text in assistant_text(result))


def test_serve_retry_limit_exhaustion_fails_after_three_serving_attempts(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("burger", 1)])
    random_calls = set_random_outcomes(
        monkeypatch, [0.9, 0.1, 0.9, 0.1, 0.9, 0.1]
    )
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("one burger"))

    assert result["status"] == "FAILED"
    assert result["final_result"] == "FAILED"
    assert result["serve_retry_attempts"] == 0
    assert result["cook_retry_attempts"] == 0
    assert result["served_order"]["success"] is False
    assert len(random_calls) == 6
    assert any("couldn’t complete your burger order" in text for text in assistant_text(result))


def test_serve_failure_apologizes_when_cook_retries_are_exhausted(
    monkeypatch, inventory, install_llm
):
    install_llm([food_order("burger", 1)])
    random_calls = set_random_outcomes(monkeypatch, [0.1, 0.1, 0.9, 0.1])
    monkeypatch.setattr("builtins.input", no_interaction)

    result = main.app.invoke(state_for("one burger"))

    assert result["status"] == "FAILED"
    assert result["final_result"] == "FAILED"
    assert result["cook_retry_attempts"] == 0
    assert result["serve_retry_attempts"] == 2
    assert len(random_calls) == 4
    assert result["served_order"]["success"] is False
    assert any("couldn’t complete your burger order" in text for text in assistant_text(result))


def test_malformed_llm_json_raises_without_changing_inventory(
    monkeypatch, inventory
):
    malformed_llm = SimpleNamespace(
        invoke=lambda _prompt: SimpleNamespace(content="not valid JSON")
    )
    monkeypatch.setattr(main, "llm", malformed_llm)
    monkeypatch.setattr("builtins.input", no_interaction)

    with pytest.raises(json.JSONDecodeError):
        main.app.invoke(state_for("I want 2 pizzas"))

    assert inventory["pizza"]["available"] == 5
