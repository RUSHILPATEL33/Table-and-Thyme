
import os
import json
import random

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import Annotated, TypedDict

# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

# Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0
)

# Restaurant menu
menu = {
    "pizza": {
        "price": 250,
        "available": 5
    },
    "burger": {
        "price": 150,
        "available": 3
    },
    "pasta": {
        "price": 100,
        "available": 2
    },
    "sandwich": {
        "price": 120,
        "available": 1
    }
}


# Place order
def take_order(dish, quantity):

    if dish not in menu:
        return {
            "success": False,
            "message": "Dish is not available!"
        }

    available = menu[dish]["available"]

    if quantity > available:
        return {
            "success": False,
            "message": f"Only {available} {dish}(s) are available."
        }

    price = menu[dish]["price"]
    total = price * quantity

    menu[dish]["available"] = available - quantity

    return {
        "success": True,
        "dish": dish,
        "quantity": quantity,
        "price": price,
        "total": total
    }


# Cook food
def cook(order):

    if not order["success"]:
        return {
            "success": False,
            "message": "Cannot cook an invalid order!"
        }

    if random.random() < 0.4:
        return {
            "success": False,
            "message": "Cooking failed. The kitchen will retry."
        }

    else:
        return {
            "success": True,
            "dish": order["dish"],
            "message": "Food cooked successfully"
        }


# Serve food
def serve(cooked_order):

    if not cooked_order["success"]:
        return {
            "success": False,
            "message": "Cannot serve food that has not cooked"
        }

    if random.random() < 0.4:
        return {
            "success": False,
            "message": "Serving failed. We will try again."
        }

    else:
        return {
            "success": True,
            "dish": cooked_order["dish"],
            "message": "Food served successfully!"
        }


# Define LangGraph State
class State(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    order: dict
    cooked_order: dict
    served_order: dict
    dish: str
    quantity: int
    customer_input: str
    available_quantity: str
    status: str
    order_retry_attempts: int
    cook_retry_attempts: int
    serve_retry_attempts: int
    final_result: str
    input_mode: str
    awaiting_input: str | None
    pending_input: str | None
    resume_node: str | None


# Add a response to the conversation and show it in the command line.
def assistant_message(content: str) -> AIMessage:
    print(content)
    return AIMessage(content=content)


# LLM node: Understand customer order
def understand_order_node(state: State):
    response = llm.invoke(
        f"""
        You are an AI agent for food ordering, not a general-purpose assistant.
        Decide if the customer is placing a food order. If so, extract one dish
        and its positive integer quantity.

        Return ONLY valid JSON in this format:
        {{
            "is_food_order": true,
            "dish": "pizza",
            "quantity": 2
        }}

        For unrelated requests or missing dish/quantity, return:
        {{"is_food_order": false, "dish": null, "quantity": null}}

        Customer order: {state['customer_input']}
        """
    )

    order_details = json.loads(response.content)

    if (
        not order_details.get("is_food_order")
        or not isinstance(order_details.get("dish"), str)
        or not isinstance(order_details.get("quantity"), int)
        or isinstance(order_details.get("quantity"), bool)
        or order_details["quantity"] <= 0
    ):
        return {
            "status": "INVALID",
            "awaiting_input": None,
            "pending_input": None,
            "resume_node": None,
            "messages": [
                assistant_message(
                    "I’m a food-ordering assistant, not a general-purpose assistant. "
                    "Please order one dish and include its quantity."
                )
            ],
        }

    return {
        "dish": order_details["dish"].strip().lower(),
        "quantity": order_details["quantity"],
        "status": "PENDING",
        "awaiting_input": None,
        "pending_input": None,
        "resume_node": None,
    }


# Check stock and confirm the requested order.
def order_node(state: State):
    dish = state["dish"]
    quantity = state["quantity"]
    available = menu.get(dish, {}).get("available", 0)

    if available <= 0:
        return {
            "available_quantity": "0",
            "status": "UNAVAILABLE",
            "messages": [
                assistant_message(
                    f"Sorry, {dish} is not available. Please choose another dish."
                )
            ],
        }

    if quantity > available:
        return {
            "available_quantity": str(available),
            "status": "PARTIAL",
            "messages": [
                assistant_message(
                    f"We have only {available} {dish}(es), but you asked for "
                    f"{quantity}. Would you like the available quantity? "
                    "Please answer yes or no."
                )
            ],
        }

    order = take_order(dish, quantity)
    if not order.get("success"):
        available = menu.get(dish, {}).get("available", 0)
        if 0 < available < quantity:
            return {
                "order": order,
                "available_quantity": str(available),
                "status": "PARTIAL",
                "messages": [
                    assistant_message(
                        f"Our stock has changed. We now have only {available} "
                        f"{dish}(es). Would you like this quantity? Please answer yes or no."
                    )
                ],
            }

        return {
            "order": order,
            "available_quantity": str(available),
            "status": "UNAVAILABLE",
            "messages": [
                assistant_message(
                    f"Sorry, we couldn't place your {dish} order. "
                    "Please place a different order."
                )
            ],
        }

    return {
        "order": order,
        "available_quantity": str(available),
        "status": "CONFIRMED",
        "messages": [
            assistant_message(f"Confirmed: {quantity} {dish}(es) are available.")
        ],
    }


def partial_order_node(state: State):
    if state.get("input_mode") == "api":
        answer = state.get("pending_input")
        if answer is None:
            return {
                "status": "AWAITING_CONFIRMATION",
                "awaiting_input": "partial_confirmation",
            }
    else:
        answer = input("Would you like to accept the available quantity? (yes/no): ")

    messages: list[BaseMessage] = [HumanMessage(content=answer)]

    normalized_answer = answer.strip().lower()
    if normalized_answer in {"yes", "y"}:
        quantity = int(state["available_quantity"])
        order = take_order(state["dish"], quantity)
        if not order.get("success"):
            available = menu.get(state["dish"], {}).get("available", 0)
            if 0 < available < quantity:
                status = (
                    "AWAITING_CONFIRMATION"
                    if state.get("input_mode") == "api"
                    else "PARTIAL"
                )
                messages.append(
                    assistant_message(
                        f"Our stock has changed. We now have only {available} "
                        f"{state['dish']}(es). Would you still like this quantity? "
                        "Please answer yes or no."
                    )
                )
                return {
                    "order": order,
                    "available_quantity": str(available),
                    "status": status,
                    "awaiting_input": (
                        "partial_confirmation"
                        if status == "AWAITING_CONFIRMATION"
                        else None
                    ),
                    "pending_input": None,
                    "resume_node": None,
                    "messages": messages,
                }

            messages.append(
                assistant_message(
                    f"Sorry, {state['dish']} is no longer available. "
                    "Please place a different order."
                )
            )
            return {
                "order": order,
                "available_quantity": str(available),
                "status": "UNAVAILABLE",
                "awaiting_input": None,
                "pending_input": None,
                "resume_node": None,
                "messages": messages,
            }

        messages.append(
            assistant_message(f"Confirmed: {quantity} {state['dish']}(es).")
        )
        return {
            "quantity": quantity,
            "order": order,
            "status": "CONFIRMED",
            "awaiting_input": None,
            "pending_input": None,
            "resume_node": None,
            "messages": messages,
        }

    if normalized_answer in {"no", "n"}:
        messages.append(
            assistant_message("Understood. Please place a different order.")
        )
        return {
            "status": "REJECTED",
            "awaiting_input": None,
            "pending_input": None,
            "resume_node": None,
            "messages": messages,
        }

    is_api = state.get("input_mode") == "api"
    messages.append(
        assistant_message(
            "I didn’t understand that. Please answer yes or no to the partial order."
        )
    )
    return {
        "status": "AWAITING_CONFIRMATION" if is_api else "PARTIAL",
        "awaiting_input": "partial_confirmation" if is_api else None,
        "pending_input": None,
        "resume_node": None,
        "messages": messages,
    }


def order_retry_node(state: State):
    remaining = state["order_retry_attempts"] - 1
    result = {
        "order_retry_attempts": remaining,
        "status": "ORDER_RETRY",
    }

    if remaining <= 0:
        result.update(
            status="FAILED",
            final_result="FAILED",
            messages=[
                assistant_message(
                    "I couldn’t confirm an order within the allowed attempts. "
                    "Your order was not placed."
                )
            ],
        )

    return result


def new_order_input_node(state: State):
    if state.get("input_mode") == "api":
        return {
            "status": "AWAITING_ORDER",
            "awaiting_input": "order",
            "pending_input": None,
            "messages": [
                assistant_message(
                    "Please enter a new food order with one dish and its quantity."
                )
            ],
        }

    customer_input = input(
        f"Please enter a new food order ({state['order_retry_attempts']} attempts remaining): "
    )
    return {
        "customer_input": customer_input,
        "messages": [HumanMessage(content=customer_input)],
    }


# Cooking node
def cooking_node(state: State):
    order = state.get("order")
    if isinstance(order, dict) and order.get("success") is True:
        cooked = cook(order)
    else:
        cooked = {
            "success": False,
            "message": "Cannot cook an invalid order!",
        }
    status = "READY" if cooked["success"] else "COOK_FAILED"
    return {
        "cooked_order": cooked,
        "status": status,
        "messages": [assistant_message(cooked["message"])],
    }


def serve_node(state: State):
    cooked_order = state.get("cooked_order")
    if isinstance(cooked_order, dict) and cooked_order.get("success") is True:
        served = serve(cooked_order)
    else:
        served = {
            "success": False,
            "message": "Cannot serve food that has not cooked",
        }
    if served["success"]:
        return {
            "served_order": served,
            "status": "COMPLETED",
            "final_result": "COMPLETED",
            "messages": [
                assistant_message(
                    f"Your order of {state['quantity']} {state['dish']}(es) is complete."
                )
            ],
        }
    return {
        "served_order": served,
        "status": "SERVE_FAILED",
        "messages": [assistant_message(served["message"])],
    }


def retry_serve_node(state: State):
    remaining = state["serve_retry_attempts"] - 1
    return {
        "serve_retry_attempts": remaining,
        "status": "SERVE_RETRY",
        "messages": [
            assistant_message(
                f"Retrying service. {remaining} serve retries remain."
            )
        ],
    }


def retry_cook_node(state: State):
    remaining = state["cook_retry_attempts"] - 1
    return {
        "cook_retry_attempts": remaining,
        "status": "COOK_RETRY",
        "messages": [
            assistant_message(
                f"Retrying the kitchen step. {remaining} cook retries remain."
            )
        ],
    }


def apologize_node(state: State):
    return {
        "status": "FAILED",
        "final_result": "FAILED",
        "messages": [
            assistant_message(
                f"Sorry, we couldn’t complete your {state['dish']} order after "
                "the available retries."
            )
        ],
    }


# Conditional routing after order confirmation
def check_order(state: State):
    order = state.get("order")
    if (
        state["status"] == "CONFIRMED"
        and isinstance(order, dict)
        and order.get("success") is True
    ):
        return "cook"
    if state["status"] == "PARTIAL":
        return "partial"
    return "retry"


def check_order_extraction(state: State):
    return "order_confirm" if state["status"] == "PENDING" else "retry"


def check_initial_route(state: State):
    return (
        "partial_order"
        if state.get("resume_node") == "partial_order"
        else "understand_order"
    )


# Conditional routing after cooking
def check_cooking(state: State):
    cooked_order = state.get("cooked_order")
    if (
        state["status"] == "READY"
        and isinstance(cooked_order, dict)
        and cooked_order.get("success") is True
    ):
        return "serve"
    if state["cook_retry_attempts"] > 0:
        return "retry"
    return "apologize"


# Conditional routing after serving
def check_serving(state: State):
    served_order = state.get("served_order")
    if (
        state["status"] == "COMPLETED"
        and isinstance(served_order, dict)
        and served_order.get("success") is True
    ):
        return "end"
    if state["status"] == "SERVE_FAILED" and state["serve_retry_attempts"] > 0:
        if state["cook_retry_attempts"] > 0:
            return "retry_serve"
    return "apologize"


def check_partial_order(state: State):
    if state["status"] == "AWAITING_CONFIRMATION":
        return "end"
    if state["status"] == "PARTIAL":
        return "partial"
    order = state.get("order")
    if (
        state["status"] == "CONFIRMED"
        and isinstance(order, dict)
        and order.get("success") is True
    ):
        return "cook"
    return "retry"


def check_order_retries(state: State):
    return "new_order" if state["order_retry_attempts"] > 0 else "end"


def check_new_order_input(state: State):
    return "end" if state["status"] == "AWAITING_ORDER" else "understand_order"


# Build LangGraph
graph = StateGraph(State)

# Register nodes
graph.add_node("understand_order", understand_order_node)
graph.add_node("order_confirm", order_node)
graph.add_node("partial_order", partial_order_node)
graph.add_node("order_retry", order_retry_node)
graph.add_node("new_order_input", new_order_input_node)
graph.add_node("cook", cooking_node)
graph.add_node("retry_cook", retry_cook_node)
graph.add_node("retry_serve", retry_serve_node)
graph.add_node("serve", serve_node)
graph.add_node("apologize", apologize_node)

# Connect nodes
graph.add_conditional_edges(
    START,
    check_initial_route,
    {
        "understand_order": "understand_order",
        "partial_order": "partial_order",
    },
)
graph.add_conditional_edges(
    "understand_order",
    check_order_extraction,
    {
        "order_confirm": "order_confirm",
        "retry": "order_retry",
    },
)

# Conditional edges
graph.add_conditional_edges(
    "order_confirm",
    check_order,
    {
        "cook": "cook",
        "partial": "partial_order",
        "retry": "order_retry",
    },
)

graph.add_conditional_edges(
    "partial_order",
    check_partial_order,
    {
        "cook": "cook",
        "retry": "order_retry",
        "end": END,
        "partial": "partial_order",
    },
)

graph.add_conditional_edges(
    "order_retry",
    check_order_retries,
    {
        "new_order": "new_order_input",
        "end": END,
    }
)
graph.add_conditional_edges(
    "new_order_input",
    check_new_order_input,
    {
        "understand_order": "understand_order",
        "end": END,
    },
)

graph.add_conditional_edges(
    "cook",
    check_cooking,
    {
        "serve": "serve",
        "retry": "retry_cook",
        "apologize": "apologize",
    }
)
graph.add_edge("retry_cook", "cook")
graph.add_edge("retry_serve", "retry_cook")

graph.add_conditional_edges(
    "serve",
    check_serving,
    {
        "end": END,
        "retry_serve": "retry_serve",
        "apologize": "apologize",
    }
)
graph.add_edge("apologize", END)

# Compile graph
app = graph.compile()


if __name__ == "__main__":
    initial_input = input("What would you like to order? ")
    initial_state = {
        "customer_input": initial_input,
        "messages": [HumanMessage(content=initial_input)],
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "status": "PENDING",
        "final_result": "",
    }

    result = app.invoke(initial_state)
    print(f"Final result: {result['final_result'] or 'FAILED'}")
    print(app.get_graph().draw_mermaid())
