from .db import init_db
from .interview_agent import chat_with_groq

# app/main.py
from fastapi.middleware.cors import CORSMiddleware
from .db import get_conn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import uuid

from .interview_agent import (
    InterviewState,
    orchestrator_step,
    feedback_agent,
)

app = FastAPI(title="Interview Practice Agent API")
init_db()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # you can restrict later to ["http://localhost:5500"] etc.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session storage (for demo)
# session_id -> {"state": InterviewState, "history": [...]}
SESSIONS: Dict[str, Dict[str, Any]] = {}


# ---------- Pydantic Models ----------


class StartRequest(BaseModel):
    student_id: int
    event_id: int
    role: str
    max_questions: int = 5


class StartResponse(BaseModel):
    session_id: str
    first_question: str


class AnswerRequest(BaseModel):
    session_id: str
    answer: str


class AnswerResponse(BaseModel):
    next_message: Optional[str]
    finished: bool


class FeedbackRequest(BaseModel):
    session_id: str


class FeedbackResponse(BaseModel):
    feedback: str

class CollegeRegister(BaseModel):
    college_name: str
    officer_name: str
    email: str
    password: str

class StudentRegister(BaseModel):
    name: str
    email: str
    college_name: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str
    role: str  # "college" or "student"

class CreateEventRequest(BaseModel):
    college_id: int
    company: str
    role: str
    created_by: int  # officer id (same as college_id for now)

class JoinEventRequest(BaseModel):
    student_id: int
    event_id: int

# ---------- Helper ----------

def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    return SESSIONS[session_id]


# ---------- Endpoints ----------

@app.post("/start", response_model=StartResponse)
def start_interview(req: StartRequest):
    """
    Initialize a new interview session.
    Returns a session_id and the first question.
    """
    # Create session_id
    session_id = str(uuid.uuid4())

    # Create state & history
    state = InterviewState(role=req.role, max_questions=req.max_questions)
    history: List[Dict[str, str]] = []

    # First orchestrator step (no user answer yet)
    state, history, bot_msg, finished = orchestrator_step(
        state=state,
        history=history,
        user_answer=None
    )

    # Store in memory
    SESSIONS[session_id] = {
        "state": state,
        "history": history,
        "finished": finished,
    }
    SESSIONS[session_id]["student_id"] = req.student_id
    SESSIONS[session_id]["event_id"] = req.event_id


    if bot_msg is None:
        raise HTTPException(status_code=500, detail="Failed to generate first question")

    return StartResponse(session_id=session_id, first_question=bot_msg)


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest):
    """
    Send an answer for the current question and get:
    - next question OR follow-up
    - finished flag (True when interview is over)
    """
    session_data = get_session(req.session_id)
    state: InterviewState = session_data["state"]
    history: List[Dict[str, str]] = session_data["history"]
    finished: bool = session_data.get("finished", False)

    if finished:
        # Already finished, no more questions
        return AnswerResponse(next_message=None, finished=True)

    # Run orchestrator step with user's answer
    state, history, bot_msg, finished = orchestrator_step(
        state=state,
        history=history,
        user_answer=req.answer
    )

    # Update session
    session_data["state"] = state
    session_data["history"] = history
    session_data["finished"] = finished
    SESSIONS[req.session_id] = session_data

    return AnswerResponse(
        next_message=bot_msg,   # could be None if interview ended
        finished=finished
    )


@app.post("/feedback", response_model=FeedbackResponse)
def get_feedback(req: FeedbackRequest):
    """
    Generate and return final feedback for the given session.
    Also saves feedback to DB for placement officer dashboard.
    """

    session_data = get_session(req.session_id)
    state: InterviewState = session_data["state"]

    # Generate feedback from agent
    feedback = feedback_agent(state)

    # 🔴 Get student + event info from session
    student_id = session_data.get("student_id")
    event_id = session_data.get("event_id")

    # 🔴 Safety check
    if student_id is None or event_id is None:
        return FeedbackResponse(feedback=feedback)

    # 🔴 Save to database
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO results (student_id, event_id, feedback) VALUES (?, ?, ?)",
        (student_id, event_id, feedback),
    )

    conn.commit()
    conn.close()

    return FeedbackResponse(feedback=feedback)



@app.get("/")
def root():
    return {"message": "Interview Practice Agent API is running"}


@app.post("/college/register")
def register_college(data: CollegeRegister):
    conn = get_conn()
    cur = conn.cursor()

    try:
        cur.execute(
            "INSERT INTO colleges (college_name, officer_name, email, password) VALUES (?, ?, ?, ?)",
            (data.college_name, data.officer_name, data.email, data.password),
        )
        conn.commit()
    except Exception as e:
        return {"error": "College already exists or DB error"}

    conn.close()
    return {"message": "College registered successfully"}


@app.post("/student/register")
def register_student(data: StudentRegister):
    conn = get_conn()
    cur = conn.cursor()

    # find college id
    cur.execute("SELECT id FROM colleges WHERE college_name=?", (data.college_name,))
    college = cur.fetchone()

    if not college:
        return {"error": "College not found. Ask officer to register first."}

    college_id = college[0]

    try:
        cur.execute(
            "INSERT INTO students (name, email, college_id, password) VALUES (?, ?, ?, ?)",
            (data.name, data.email, college_id, data.password),
        )
        conn.commit()
    except:
        return {"error": "Student already exists"}

    conn.close()
    return {"message": "Student registered successfully"}

@app.post("/login")
def login(data: LoginRequest):
    conn = get_conn()
    cur = conn.cursor()

    if data.role == "college":
        cur.execute(
            "SELECT id, college_name FROM colleges WHERE email=? AND password=?",
            (data.email, data.password),
        )
        user = cur.fetchone()

        if not user:
            return {"error": "Invalid login"}

        return {
            "message": "Login success",
            "role": "college",
            "college_id": user[0],
            "college_name": user[1],
        }

    elif data.role == "student":
        cur.execute(
            "SELECT id, name, college_id FROM students WHERE email=? AND password=?",
            (data.email, data.password),
        )
        user = cur.fetchone()

        if not user:
            return {"error": "Invalid login"}

        return {
            "message": "Login success",
            "role": "student",
            "student_id": user[0],
            "name": user[1],
            "college_id": user[2],
        }

    else:
        return {"error": "Invalid role"}


@app.post("/create_event")
def create_event(data: CreateEventRequest):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO events (college_id, company, role, created_by) VALUES (?, ?, ?, ?)",
        (data.college_id, data.company, data.role, data.created_by),
    )
    conn.commit()

    event_id = cur.lastrowid
    conn.close()

    return {
        "message": "Event created",
        "event_id": event_id
    }


@app.get("/events/{college_id}")
def get_events(college_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        "SELECT id, company, role FROM events WHERE college_id=?",
        (college_id,),
    )

    rows = cur.fetchall()
    conn.close()

    events = []
    for r in rows:
        events.append({
            "event_id": r[0],
            "company": r[1],
            "role": r[2]
        })

    return {"events": events}


@app.get("/dashboard/{event_id}")
def officer_dashboard(event_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT students.name, events.company, events.role, results.feedback
        FROM results
        JOIN students ON students.id = results.student_id
        JOIN events ON events.id = results.event_id
        WHERE results.event_id = ?
    """, (event_id,))

    rows = cur.fetchall()
    conn.close()

    data = []
    for r in rows:
        data.append({
            "student_name": r[0],
            "company": r[1],
            "role": r[2],
            "feedback": r[3]
        })

    return {"results": data}

@app.get("/cohort_insights/{event_id}")
def cohort_insights(event_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT students.name, results.feedback
        FROM results
        JOIN students ON students.id = results.student_id
        WHERE results.event_id = ?
    """, (event_id,))

    rows = cur.fetchall()
    conn.close()

    if not rows:
        return {"message": "No data yet"}

    text_block = ""
    for r in rows:
        text_block += f"Student: {r[0]}\nFeedback: {r[1]}\n\n"

    prompt = f"""
You are a placement analytics AI.

Analyze this cohort interview data and provide:

1. Common weaknesses
2. Strong performers pattern
3. Risk students pattern
4. Suggested intervention for placement officer

Data:
{text_block}
"""

    messages = [
        {"role": "system", "content": "You are a placement intelligence analyst."},
        {"role": "user", "content": prompt}
    ]

    insights = chat_with_groq(messages, temperature=0.4)

    return {"insights": insights}


@app.get("/readiness/{event_id}")
def readiness_scores(event_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT students.id, students.name, results.feedback
        FROM results
        JOIN students ON students.id = results.student_id
        WHERE results.event_id = ?
    """, (event_id,))

    rows = cur.fetchall()
    conn.close()

    if not rows:
        return {"message": "No interview data yet"}

    results_data = []

    for r in rows:
        student_id = r[0]
        name = r[1]
        feedback = r[2]

        prompt = f"""
You are an interview readiness evaluator.

Based on this feedback, generate:

- readiness_score (0-100)
- risk_level (Low/Medium/High)
- mismatch_flag (Yes/No)
- short_reason

Feedback:
{feedback}

Return in JSON format.
"""

        messages = [
            {"role": "system", "content": "You evaluate placement readiness."},
            {"role": "user", "content": prompt}
        ]

        analysis = chat_with_groq(messages, temperature=0.3)

        results_data.append({
            "student": name,
            "analysis": analysis
        })

    return {"readiness": results_data}
