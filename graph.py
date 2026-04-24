print("GRAPH FILE STARTED")
import os
from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Optional, List, Annotated

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

def make_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        streaming=True,
    )

class ClassifierState(TypedDict):
    user_input: str
    intent:     Optional[str]
    urgency:    Optional[str]


class MainState(TypedDict):
    messages:  Annotated[List[BaseMessage], add_messages]
    intent:    Optional[str]
    urgency:   Optional[str]
    response:  Optional[str]
    thread_id: str


def build_classifier_subgraph():

    def classify_intent(state: ClassifierState) -> ClassifierState:
        text = state["user_input"].lower()

        if any(w in text for w in ["complaint", "broken", "issue", "bug", "error", "problem", "not working"]):
            intent = "complaint"
        elif any(w in text for w in ["hi", "hello", "hey", "how are you", "thanks", "thank you", "bye"]):
            intent = "chitchat"
        else:
            intent = "question"

        urgency = "high" if any(w in text for w in [
            "urgent", "asap", "immediately", "critical", "emergency", "right now", "help!"
        ]) else "low"

        return {"intent": intent, "urgency": urgency}

    def validate(state: ClassifierState) -> ClassifierState:
        return state

    sg = StateGraph(ClassifierState)
    sg.add_node("classify_intent", classify_intent)
    sg.add_node("validate",        validate)
    sg.add_edge(START,             "classify_intent")
    sg.add_edge("classify_intent", "validate")
    sg.add_edge("validate",        END)
    return sg.compile()


_classifier_subgraph = build_classifier_subgraph()

def run_classifier(state: MainState) -> dict:
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )
    result = _classifier_subgraph.invoke({
        "user_input": last_human,
        "intent":     None,
        "urgency":    None,
    })
    print(f"\n  [subgraph] intent={result['intent']}  urgency={result['urgency']}")
    return {"intent": result["intent"], "urgency": result["urgency"]}


def generate_response(state: MainState) -> Command:
    
    llm = make_llm()

    system = SystemMessage(content=(
        f"You are a helpful, concise assistant.\n"
        f"User's intent: {state['intent']} | urgency: {state['urgency']}.\n"
        f"If urgency is high, acknowledge it first.\n"
        f"Keep replies focused and clear."
    ))

    conversation = [system] + list(state["messages"])

    print("\n🤖 AI: ", end="", flush=True)

    full_text = ""

    # llm.stream() → token-by-token generator
    for chunk in llm.stream(conversation):
        if chunk.content:
            print(chunk.content, end="", flush=True)
            full_text += chunk.content

    print()  # newline after full response

    ai_msg    = AIMessage(content=full_text)
    next_node = "human_review" if state["urgency"] == "high" else "send"

    return Command(
        update={"messages": [ai_msg], "response": full_text},
        goto=next_node,
    )


def human_review(state: MainState) -> Command:
   
    decision = interrupt({
        "response": state["response"],
        "intent":   state["intent"],
        "urgency":  state["urgency"],
    })

    if decision.get("approved"):
        return Command(goto="send")
    else:
        rejection_msg = AIMessage(content="❌ Rejected by reviewer.")
        return Command(
            update={"messages": [rejection_msg], "response": None},
            goto=END,
        )


def send(state: MainState) -> dict:
    return {}

_memory = InMemorySaver()


def build_graph():
    g = StateGraph(MainState)
    g.add_node("run_classifier",    run_classifier)
    g.add_node("generate_response", generate_response)
    g.add_node("human_review",      human_review)
    g.add_node("send",              send)
    g.add_edge(START,               "run_classifier")
    g.add_edge("run_classifier",    "generate_response")
    g.add_edge("send",              END)
    return g.compile(checkpointer=_memory)


APP = build_graph()


def get_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def get_current_state(thread_id: str) -> dict:
    snapshot = APP.get_state(get_config(thread_id))
    return snapshot.values if snapshot else {}


def get_state_history(thread_id: str) -> list:
    history = list(APP.get_state_history(get_config(thread_id)))
    history.reverse()  # oldest first
    return history


def format_checkpoint(cp) -> dict:
    cfg    = cp.config.get("configurable", {})
    meta   = cp.metadata or {}
    values = cp.values or {}
    msgs   = values.get("messages", [])
    ns_raw = cfg.get("checkpoint_ns", "")
    return {
        "checkpoint_id": (cfg.get("checkpoint_id") or "?")[:10] + "…",
        "checkpoint_ns": ns_raw if ns_raw else "(main graph)",
        "step":          meta.get("step", "?"),
        "source":        meta.get("source", "?"),
        "next_nodes":    list(cp.next) if cp.next else ["[END]"],
        "intent":        values.get("intent", "—"),
        "urgency":       values.get("urgency", "—"),
        "msg_count":     len(msgs),
    }


# ════════════════════════════════════════════════════════════════
# TERMINAL RUNNER
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    thread_id = "terminal-demo"
    print("=" * 55)
    print("  LangGraph Terminal Demo")
    print("  Commands: 'history', 'exit'")
    print("  Tip: 'urgent help asap!' → triggers human review")
    print("=" * 55)

    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user:
            continue

        if user.lower() == "exit":
            print("Bye!")
            break

        # ── Show checkpoint history ────────────────────────────
        if user.lower() == "history":
            history = get_state_history(thread_id)
            if not history:
                print("  No checkpoints yet. Send a message first.")
            else:
                print(f"\n  📋 {len(history)} checkpoints for thread '{thread_id}':\n")
                for cp in history:
                    fmt = format_checkpoint(cp)
                    ns  = fmt["checkpoint_ns"]
                    # Subgraph checkpoints alag color/prefix
                    prefix = "    [SUBGRAPH] " if ":" in ns else "    [main]     "
                    print(
                        f"{prefix}step={fmt['step']} | source={fmt['source']} | "
                        f"ns={ns}"
                    )
                    print(
                        f"               next={fmt['next_nodes']} | "
                        f"intent={fmt['intent']} | urgency={fmt['urgency']} | "
                        f"msgs={fmt['msg_count']}"
                    )
            continue

        # ── Run the graph ──────────────────────────────────────
        # Streaming tokens will appear inside generate_response node
        # via llm.stream() → print(chunk, end="", flush=True)
        result = APP.invoke(
            {
                "messages":  [HumanMessage(content=user)],
                "thread_id": thread_id,
            },
            config=get_config(thread_id),
        )

        # ── Check if graph paused at interrupt ─────────────────
        current = APP.get_state(get_config(thread_id))

        if current and current.next and "human_review" in current.next:
            print("\n" + "⚠️  " * 12)
            print("  HUMAN REVIEW REQUIRED")
            print(f"  Intent: {result.get('intent')} | Urgency: {result.get('urgency')}")
            print("⚠️  " * 12)

            decision = input("  Approve response? (yes/no): ").strip().lower()

            # Command(resume=...) → graph resumes from checkpoint
            # InMemorySaver ne state save kiya tha — wahin se chalega
            final = APP.invoke(
                Command(resume={"approved": decision == "yes"}),
                config=get_config(thread_id),
            )

            if decision != "yes":
                msgs    = final.get("messages", [])
                ai_msgs = [m for m in msgs if isinstance(m, AIMessage)]
                if ai_msgs:
                    print(f"\n🤖 Final: {ai_msgs[-1].content}")

        # ── State summary after each turn ──────────────────────
        state = get_current_state(thread_id)
        msgs  = state.get("messages", [])
        print(
            f"\n  [state] intent={state.get('intent')} | "
            f"urgency={state.get('urgency')} | "
            f"msgs_in_memory={len(msgs)}"
        )
        