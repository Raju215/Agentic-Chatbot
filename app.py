# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                    🤖 LangGraph Agentic AI — Streamlit App                  ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  Project   : Agentic AI Chatbot with Tool Use & Adaptive Routing            ║
# ║  Framework : LangGraph + LangChain + Streamlit                              ║
# ║  LLM       : Groq  →  llama-3.1-8b-instant  (fast inference)               ║
# ║  Tools     : Tavily Web Search · DuckDuckGo Fallback                        ║
# ║  Memory    : Streamlit session_state (in-session persistence)               ║
# ║                                                                              ║
# ║  Architecture                                                                ║
# ║  ──────────                                                                  ║
# ║  User Input                                                                  ║
# ║      │                                                                       ║
# ║      ▼                                                                       ║
# ║  [Agent Node]  ←────────────────────────────────────────┐                   ║
# ║      │  decide: answer directly OR call a tool          │                   ║
# ║      ▼                                                   │                   ║
# ║  [Tool Node]  →  run tool  →  return result  ──────────►┘                   ║
# ║      │  (loop until agent decides to stop)                                  ║
# ║      ▼                                                                       ║
# ║  [END]  →  stream final answer to Streamlit                                  ║
# ║                                                                              ║
# ║  How to run                                                                  ║
# ║  ──────────                                                                  ║
# ║  1. pip install -r requirements.txt                                          ║
# ║  2. Set GROQ_API_KEY and TAVILY_API_KEY in Streamlit secrets or .env        ║
# ║  3. streamlit run app.py                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── STEP 1: Standard library & environment setup ─────────────────────────────
import os
import json
from typing import Annotated, TypedDict

from dotenv import load_dotenv           # pip install python-dotenv

# Load .env if present (GROQ_API_KEY, TAVILY_API_KEY)
load_dotenv()

# ── STEP 2: Streamlit — UI layer ──────────────────────────────────────────────
import streamlit as st

# Page configuration — must be the first Streamlit call
st.set_page_config(
    page_title="LangGraph Agentic AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── STEP 3: LangChain / LangGraph imports ─────────────────────────────────────
from langchain_groq import ChatGroq                          # Groq LLM wrapper
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages                # reducer that appends messages
from langgraph.prebuilt import ToolNode, tools_condition       # prebuilt tool runner


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: API key resolution
#   Priority order:
#     1. st.secrets (Streamlit Cloud deployment)
#     2. os.environ / .env file (local dev)
# ═══════════════════════════════════════════════════════════════════════════════
def _get_secret(key: str) -> str | None:
    """Fetch a secret from Streamlit secrets first, then environment."""
    try:
        return st.secrets[key]
    except (KeyError, FileNotFoundError):
        return os.getenv(key)


GROQ_API_KEY   = _get_secret("GROQ_API_KEY")
TAVILY_API_KEY = _get_secret("TAVILY_API_KEY")

# Propagate to env so LangChain wrappers pick them up automatically
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"]   = GROQ_API_KEY
if TAVILY_API_KEY:
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: LangGraph State definition
#   TypedDict keeps the graph state typed and explicit.
#   `add_messages` is an "annotated reducer" — instead of replacing the list,
#   LangGraph will APPEND new messages to the existing list automatically.
# ═══════════════════════════════════════════════════════════════════════════════
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation history


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: Build the LangGraph agent (cached per session so it isn't rebuilt
#          on every Streamlit re-run)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def build_agent(groq_api_key: str, tavily_api_key: str, model_name: str):
    """
    Construct and compile the LangGraph ReAct-style agent.

    Returns the compiled graph (callable app) or raises on misconfiguration.
    """

    # ── 6a: Tool setup ──────────────────────────────────────────────────────
    os.environ["GROQ_API_KEY"]   = groq_api_key
    os.environ["TAVILY_API_KEY"] = tavily_api_key

    # Tavily web search — returns up to 3 results per query
    web_search = TavilySearchResults(
        max_results=3,
        description="Search the web for current information, news, and facts.",
    )

    tools = [web_search]   # add more tools here (e.g. Python REPL, calculator)

    # ── 6b: LLM setup ───────────────────────────────────────────────────────
    #   llama-3.1-8b-instant: Groq's fastest model — ideal for agentic loops
    #   that need many LLM calls without latency build-up.
    #   temperature=0  → deterministic; set higher for creative tasks.
    llm = ChatGroq(
        model=model_name,
        temperature=0,
        streaming=True,           # enables token-by-token streaming in Streamlit
    )

    # Bind tools to the LLM so it knows which functions it can call
    llm_with_tools = llm.bind_tools(tools)

    # ── 6c: System prompt ───────────────────────────────────────────────────
    SYSTEM_PROMPT = (
        "You are a helpful, honest AI assistant with access to web search.\n"
        "Use the web search tool when:\n"
        "  • The question requires current or real-time information.\n"
        "  • You are unsure about a fact or it might have changed.\n"
        "Always cite your sources when you use search results.\n"
        "Be concise and direct in your answers."
    )

    # ── 6d: Node definitions ─────────────────────────────────────────────────
    def agent_node(state: AgentState) -> dict:
        """
        Core reasoning node.
        Prepends the system message and calls the LLM (with tools bound).
        The LLM output is either:
          • A plain AIMessage  → graph routes to END
          • An AIMessage with tool_calls → graph routes to ToolNode
        """
        system_msg = SystemMessage(content=SYSTEM_PROMPT)
        response   = llm_with_tools.invoke([system_msg] + state["messages"])
        # add_messages reducer will append response to state["messages"]
        return {"messages": [response]}

    # ── 6e: Graph construction ───────────────────────────────────────────────
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))   # ToolNode runs the chosen tool(s)

    # Entry point
    graph.add_edge(START, "agent")

    # Conditional routing after the agent node:
    #   tools_condition returns "tools" if there are tool_calls, else END
    graph.add_conditional_edges("agent", tools_condition)

    # After tools run, always go back to the agent for the next reasoning step
    graph.add_edge("tools", "agent")

    return graph.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Streamlit sidebar — configuration panel
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()

    # Model selection — llama-3.1-8b-instant is the primary requirement
    model_name = st.selectbox(
        "Groq Model",
        options=[
            "llama-3.1-8b-instant",     # ← default (fast, efficient)
            "llama-3.3-70b-versatile",  # larger, more capable
            "llama3-8b-8192",           # older 8B variant
            "gemma2-9b-it",             # Google Gemma via Groq
        ],
        index=0,
        help="llama-3.1-8b-instant is the fastest option for agentic loops.",
    )

    st.divider()

    # Allow override of API keys in the UI (useful when not using .env or secrets)
    groq_key_input   = st.text_input(
        "GROQ_API_KEY",
        value=GROQ_API_KEY or "",
        type="password",
        placeholder="gsk_…",
    )
    tavily_key_input = st.text_input(
        "TAVILY_API_KEY",
        value=TAVILY_API_KEY or "",
        type="password",
        placeholder="tvly-…",
    )

    # Resolve final keys (sidebar input overrides env if provided)
    final_groq_key   = groq_key_input   or GROQ_API_KEY   or ""
    final_tavily_key = tavily_key_input or TAVILY_API_KEY or ""

    st.divider()

    # Clear conversation history
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Built with LangGraph · LangChain · Groq · Streamlit")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: Main content area — page title & key validation
# ═══════════════════════════════════════════════════════════════════════════════
st.title("🤖 LangGraph Agentic AI")
st.caption(f"Powered by **{model_name}** via Groq · Web search via Tavily")

# Guard: require both API keys before rendering the chat
if not final_groq_key:
    st.warning("⚠️ Please enter your **GROQ_API_KEY** in the sidebar to continue.")
    st.stop()

if not final_tavily_key:
    st.warning("⚠️ Please enter your **TAVILY_API_KEY** in the sidebar to continue.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: Build (or retrieve cached) agent
# ═══════════════════════════════════════════════════════════════════════════════
try:
    agent = build_agent(final_groq_key, final_tavily_key, model_name)
except Exception as e:
    st.error(f"❌ Failed to initialise agent: {e}")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: Conversation history — stored in Streamlit session_state
#   session_state persists across re-runs within the same browser session.
#   Format: list of {"role": "user"|"assistant", "content": str}
# ═══════════════════════════════════════════════════════════════════════════════
if "messages" not in st.session_state:
    st.session_state.messages = []   # initialise on first load

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11: Chat input & agent invocation
# ═══════════════════════════════════════════════════════════════════════════════
if user_input := st.chat_input("Ask me anything…"):

    # 11a: Display and persist the user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 11b: Convert session history → LangChain message objects for the graph
    #       The graph state holds the full history so the agent has context.
    lc_messages = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_messages.append(AIMessage(content=msg["content"]))

    # 11c: Stream the agent response token-by-token
    with st.chat_message("assistant"):
        response_placeholder = st.empty()   # will be updated on each token
        full_response = ""

        # stream=True makes LangGraph emit events as they happen.
        # We listen for "messages" events (token chunks from the LLM).
        try:
            for event in agent.stream(
                {"messages": lc_messages},
                stream_mode="values",         # emit full state snapshot per step
            ):
                # The last message in the snapshot is the most recent output
                last_msg = event["messages"][-1]

                # Only display AI text messages (skip ToolMessage internals)
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    full_response = last_msg.content
                    response_placeholder.markdown(full_response + "▌")  # cursor

            # Final render without the blinking cursor
            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"❌ Error: {e}"
            response_placeholder.error(full_response)

    # 11d: Persist assistant reply to session history
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 12: Optional debug expander — shows raw graph state (dev mode)
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.messages:
    with st.expander("🛠️ Debug — raw message history", expanded=False):
        st.json(st.session_state.messages)
