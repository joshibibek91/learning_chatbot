import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# ── App setup ─────────────────────────────────────────────────
app = FastAPI(title="Goal-Oriented Learning Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── System prompt ─────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a goal-oriented learning assistant. Help students define clear learning goals, "
    "build structured study plans, and track their progress over the conversation. "
    "Always reference the student's stated learning goals when providing guidance."
)

# ── In-memory session store ───────────────────────────────────
# key = session_id, value = { "history": [...], "goals": [...] }
sessions: dict = {}

# ── Request and response models ───────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    user_input: str
    api_key: str

class ChatResponse(BaseModel):
    reply: str
    learning_goals: list[str]

# ── Helper: get or create session ─────────────────────────────
def get_session(session_id: str) -> dict:
    if session_id not in sessions:
        sessions[session_id] = {
            "history": [],
            "goals": []
        }
    return sessions[session_id]

# ── Routes ────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Learning Assistant API is running."}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    # 1. Validate API key by initializing LLM
    try:
        os.environ["GOOGLE_API_KEY"] = request.api_key
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid API key: {e}")

    # 2. Load session
    session = get_session(request.session_id)

    # 3. Goal detection — same logic as original
    goal_keywords = ['goal', 'learn', 'want to', 'studying', 'study', 'understand', 'master']
    if any(kw in request.user_input.lower() for kw in goal_keywords):
        session["goals"].append(request.user_input)

    # 4. Build dynamic context — same logic as original
    context = SYSTEM_PROMPT
    if session["goals"]:
        context += "\n\nStudent's stated learning goals:\n" + "\n".join(
            f"- {g}" for g in session["goals"]
        )

    # 5. Assemble messages — same logic as original
    messages = [SystemMessage(content=context)]
    messages.extend(session["history"][-20:])
    messages.append(HumanMessage(content=request.user_input))

    # 6. Call LLM
    try:
        response = llm.invoke(messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    # 7. Save to session history
    session["history"].append(HumanMessage(content=request.user_input))
    session["history"].append(AIMessage(content=response.content))

    return ChatResponse(
        reply=response.content,
        learning_goals=session["goals"]
    )


@app.get("/session/{session_id}")
def get_session_info(session_id: str):
    """Check what goals and history a session has."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    session = sessions[session_id]
    return {
        "session_id": session_id,
        "total_messages": len(session["history"]),
        "learning_goals": session["goals"]
    }


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    """Clear a session's history and goals."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    sessions.pop(session_id)
    return {"message": f"Session {session_id} cleared."}