"""The next version: a clearer node name, a renamed key and a new one."""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from midrunswap.ledger import Ledger


class State(TypedDict):
    order: str
    total: int
    currency: str
    log: Annotated[list[str], operator.add]


ledger = Ledger("actions.db")


def manager_approval(state: State) -> dict:
    interrupt(f"Refund {state['total']} {state['currency']} for {state['order']}?")
    return {"log": ["approved by a manager"]}


def pay(state: State) -> dict:
    ledger.once(f"pay:{state['order']}", lambda: print("PAID", state["order"], state["total"]))
    return {"log": ["paid"]}


def build() -> StateGraph:
    graph = StateGraph(State)
    graph.add_node("manager_approval", manager_approval)
    graph.add_node("pay", pay)
    graph.add_edge(START, "manager_approval")
    graph.add_edge("manager_approval", "pay")
    graph.add_edge("pay", END)
    return graph
