import uuid
from typing import TypedDict, Optional, List
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

# =========================
# 1. STATE
# =========================

class State(TypedDict):
    user_input: str
    intent: Optional[str]
    urgency: Optional[str]
    info: Optional[List[str]]
    response: Optional[str]


# =========================
# 2. LLM
# =========================

llm = AzureChatOpenAI(
    azure_deployment="gpt-4.1-mini",
    api_version="2024-12-01-preview",
    azure_endpoint="https://oai-learning-uks.openai.azure.com/",
)


# =========================
# 3. NODES
# =========================

# 🔹 Classify intent (FIXED 🔥)
def classify(state: State):
    text = state["user_input"].lower()

    intent = "question"
    urgency = "low"

    if "complaint" in text or "broken" in text or "issue" in text:
        intent = "complaint"

    if "urgent" in text or "asap" in text or "immediately" in text:
        urgency = "high"

    print(f"🔍 Intent: {intent}, Urgency: {urgency}")

    return {"intent": intent, "urgency": urgency}


# 🔹 Fetch info
def fetch_info(state: State):
    print("📂 Fetching info...")
    return {
        "info": [
            "Relevant info 1",
            "Relevant info 2"
        ]
    }


# 🔹 Generate response
def generate_response(state: State) -> Command:
    print("➡️ Inside generate node")

    prompt = f"""
    User: {state['user_input']}
    Intent: {state['intent']}
    Urgency: {state['urgency']}

    Info: {state.get('info')}

    Write helpful response.
    """

    res = llm.invoke(prompt)

    # 🔥 Decision
    if state["urgency"] == "high":
        print("🚨 Going to HUMAN REVIEW")
        goto = "human_review"
    else:
        print("✅ Going to SEND")
        goto = "send"

    return Command(
        update={"response": res.content},
        goto=goto
    )


# 🔹 Human review (INTERRUPT)
def human_review(state: State) -> Command:
    print("🔥 HUMAN REVIEW NODE HIT")

    decision = interrupt({
        "message": state["response"],
        "action": "Approve?"
    })

    if decision.get("approved"):
        print("✅ Approved by human")
        return Command(goto="send")
    else:
        print("❌ Rejected by human")
        return Command(goto=END)


# 🔹 Send response
def send(state: State):
    print("\n🤖 AI Response:")
    print(state["response"])
    return state


# =========================
# 4. GRAPH
# =========================

builder = StateGraph(State)

builder.add_node("classify", classify)
builder.add_node("fetch_info", fetch_info)
builder.add_node("generate", generate_response)
builder.add_node("human_review", human_review)
builder.add_node("send", send)

builder.add_edge(START, "classify")
builder.add_edge("classify", "fetch_info")
builder.add_edge("fetch_info", "generate")
builder.add_edge("send", END)

# Memory (REQUIRED for interrupt)
memory = InMemorySaver()
app = builder.compile(checkpointer=memory)


# =========================
# 5. RUN LOOP
# =========================

config = {"configurable": {"thread_id": "1"}}

while True:
    user = input("\nYou: ")

    if user == "exit":
        break

    result = app.invoke({"user_input": user}, config)

    # DEBUG (important)
    print("🔎 Raw Result:", result)

    # 🔥 HANDLE INTERRUPT
    if "__interrupt__" in result:
        print("\n⚠️ Needs approval")

        msg = result["__interrupt__"][-1].valuet
        print("📩 Message:", msg)

        decision = input("Approve? (yes/no): ")

        cmd = Command(resume={"approved": decision.lower() == "yes"})
        result = app.invoke(cmd, config)

    print("✅ Done\n")