"""The refund agent as it runs today. ``python examples/old_agent.py`` creates paused runs."""

import operator
import sqlite3
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from midrunswap.ledger import Ledger


class State(TypedDict):
    order: str
    amount: int
    log: Annotated[list[str], operator.add]


ledger = Ledger("actions.db")


def approve(state: State) -> dict:
    interrupt(f"Refund {state['amount']} for {state['order']}?")
    return {"log": ["approved"]}


def pay(state: State) -> dict:
    ledger.once(f"pay:{state['order']}", lambda: print("PAID", state["order"], state["amount"]))
    return {"log": ["paid"]}


def build() -> StateGraph:
    graph = StateGraph(State)
    graph.add_node("approve", approve)
    graph.add_node("pay", pay)
    graph.add_edge(START, "approve")
    graph.add_edge("approve", "pay")
    graph.add_edge("pay", END)
    return graph


if __name__ == "__main__":
    db = sqlite3.connect("threads.db", check_same_thread=False)
    agent = build().compile(checkpointer=SqliteSaver(db))
    for i in range(20):
        config = {"configurable": {"thread_id": f"refund-{i}"}}
        agent.invoke({"order": f"A{i}", "amount": 100 + i, "log": []}, config)
    print("20 refunds are waiting for approval in threads.db")
