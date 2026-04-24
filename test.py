# [1] Setup database
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///Chinook.db")


# [2] Define runtime context
from dataclasses import dataclass
from langchain_community.utilities import SQLDatabase

# define context structure to support dependency injection
@dataclass
class RuntimeContext:
    db: SQLDatabase


# [3] Create tool to execute SQL
from langchain_core.tools import tool
from langgraph.runtime import get_runtime

@tool
def execute_sql(query: str) -> str:
    """Execute a SQLite command and return results."""
    runtime = get_runtime(RuntimeContext)
    db = runtime.context.db

    try:
        return db.run(query)
    except Exception as e:
        return f"Error: {e}"
    

    # [4] Define system prompt
SYSTEM_PROMPT = """You are a careful SQLite analyst.

Rules:
- Think step-by-step.
- When you need data, call the tool `execute_sql` with ONE SELECT query.
- Read-only only; no INSERT/UPDATE/DELETE/ALTER/DROP/CREATE/REPLACE/TRUNCATE.
- Limit to 5 rows of output unless the user explicitly asks otherwise.
- If the tool returns 'Error:', revise the SQL and try again.
- Prefer explicit column lists; avoid SELECT *.
"""


# [5] Create agent
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-5",
    tools=[execute_sql],
    system_prompt=SYSTEM_PROMPT,
    context_schema=RuntimeContext,
)


# [6] Display agent graph (optional visualization)
from IPython.display import Image, display

display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

# [7] Run a query using the agent
question = "Which table has the largest number of entries?"

for step in agent.stream(
    {"messages": [{"role": "user", "content": question}]}
):
    print(step)


    # [9] Run query with context + pretty print output

    question = "Please list all of the tables?"

for step in agent.stream(
    {"messages": question},
    context={"db": db},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()

    # Try your own query
question = "TRY YOUR OWN QUERY HERE"

for step in agent.stream(
    {"messages": question},
    context={"db": db},
    stream_mode="values",
):
    step["messages"][-1].pretty_print()

    # Alternative formats — Strings

from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-5-nano",
    system_prompt="You are a terse sports poet.",  # This becomes a SystemMessage internally
)

# Using string instead of structured message
result = agent.invoke(
    {"messages": "Tell me about baseball"}  # Treated as HumanMessage internally
)

print(result["messages"][-1].content)


# Dictionaries example

result = agent.invoke(
    {"messages": {"role": "user", "content": "Write a haiku about sprinters"}}
)

print(result["messages"][-1].content)

# [8] Using dictionary format for messages
result = agent.invoke(
    {"messages": {"role": "user", "content": "Write a haiku about sprinters"}}
)

print(result["messages"][-1].content)


# Example of multiple roles
messages = [
    {
        "role": "system",
        "content": "You are a sports poetry expert who completes haikus that have been started",
    },
    {
        "role": "user",
        "content": "Write a haiku about sprinters",
    },
    {
        "role": "assistant",
        "content": "Feet don't fail me...",
    },
]


# [9] Creating a tool
from langchain_core.tools import tool

@tool
def check_haiku_lines(text: str):
    """Check if the given haiku text has valid structure.
    
    Returns None if it's correct, otherwise an error message.
    """
    lines = text.split("\n")
    
    if len(lines) != 3:
        return "Haiku must have exactly 3 lines."
    
    # (Optional: syllable check can be added here)
    return None