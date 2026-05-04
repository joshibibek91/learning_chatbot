
# Project: Goal-Oriented Learning Assistant
# Chatbot Development
# A persistent chatbot that tracks student learning goals.

import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="Learning Assistant", page_icon="🎓")
st.title("🎓 Goal-Oriented Learning Assistant")

# ── Sidebar: API key input ────────────────────────────────────
with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Enter your Google API Key", type="password")
    st.caption("Get your free key at aistudio.google.com")
    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.learning_goals = []
        st.rerun()

# ── Stop here if no API key yet ───────────────────────────────
if not api_key:
    st.info("Please enter your Google API key in the sidebar to begin.")
    st.stop()

# ── Session state: persistent memory across turns ─────────────
if "messages" not in st.session_state:
    st.session_state.messages = []        # conversation history

if "learning_goals" not in st.session_state:
    st.session_state.learning_goals = []  # extracted goal statements

# ── LLM + system prompt ───────────────────────────────────────
os.environ["GOOGLE_API_KEY"] = api_key

try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
    test = llm.invoke([HumanMessage(content="hi")])
except Exception as e:
    st.error("❌ Invalid API key or connection failed. Please check your key and try again.")
    st.caption(f"Error detail: {e}")
    st.stop()

SYSTEM_PROMPT = (
    "You are a goal-oriented learning assistant. Help students define clear learning goals, "
    "build structured study plans, and track their progress over the conversation. "
    "Always reference the student's stated learning goals when providing guidance."
)

# ── Show tracked goals in sidebar ────────────────────────────
with st.sidebar:
    if st.session_state.learning_goals:
        st.subheader("📌 Your learning goals")
        for g in st.session_state.learning_goals:
            st.caption(f"• {g}")

# ── Display existing chat history ─────────────────────────────
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# ── Chat input box ────────────────────────────────────────────
user_input = st.chat_input("Type your message here...")

if user_input:

    # 1. Goal detection — same logic as original
    goal_keywords = ['goal', 'learn', 'want to', 'studying', 'study', 'understand', 'master']
    if any(kw in user_input.lower() for kw in goal_keywords):
        st.session_state.learning_goals.append(user_input)

    # 2. Build dynamic context — same logic as original
    context = SYSTEM_PROMPT
    if st.session_state.learning_goals:
        context += "\n\nStudent's stated learning goals:\n" + "\n".join(
            f"- {g}" for g in st.session_state.learning_goals
        )

    # 3. Assemble messages — same logic as original
    messages = [SystemMessage(content=context)]
    messages.extend(st.session_state.messages[-20:])
    messages.append(HumanMessage(content=user_input))

    # 4. Show user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # 5. Call LLM and show response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(messages)
        st.markdown(response.content)

    # 6. Save to session state
    st.session_state.messages.append(HumanMessage(content=user_input))
    st.session_state.messages.append(AIMessage(content=response.content))