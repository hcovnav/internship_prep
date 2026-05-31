import sqlite3
import os
import string
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Optional
from fastapi.responses import FileResponse

# Import Google Auth libraries
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

# --- Pydantic Models for API Requests/Responses ---
# User identity is securely extracted from the JWT token dependency, 
# so user_id is intentionally omitted from these client payloads.
class AnswerSubmit(BaseModel):
    question_id: int
    user_answer: str

class StateUpdate(BaseModel):
    outer_index: int
    inner_index: int

class PermaSkip(BaseModel):
    question_id: int

# --- Configuration ---
DB_FILE = os.getenv("DB_FILE", "snowball_study.db")
PASS_THRESHOLD = int(os.getenv("PASS_THRESHOLD", 67))

# For production, set GOOGLE_CLIENT_ID in your environment variables or .env file
CLIENT_ID = os.getenv(
    "GOOGLE_CLIENT_ID"
)

app = FastAPI(title="Internship Prep Simulator API")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Enable CORS for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Security Dependency ---
security = HTTPBearer()

def get_current_user(credentials: HTTPAuthorizationCredentials = Security(security)) -> str:
    """
    Verifies the Google JWT token passed in the Authorization header.
    Returns the authenticated user's unique Google ID (sub).
    """
    token = credentials.credentials
    try:
        # Cryptographically verify the token against Google's servers
        idinfo = id_token.verify_oauth2_token(token, google_requests.Request(), CLIENT_ID)
        return idinfo['sub']
    except ValueError:
        # Rejects invalid, expired, or tampered tokens
        raise HTTPException(status_code=401, detail="Invalid authentication token")

# --- Database Dependency ---
def get_db():
    """Yields a database connection and ensures it is closed after the request."""
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# --- Similarity Algorithm ---
def calculate_similarity(str1: str, str2: str) -> int:
    """Calculates a normalized similarity score between two strings (0-100)."""
    def normalize(s: str):
        s = s.lower()
        s = s.translate(str.maketrans('', '', string.punctuation))
        return [w for w in s.split() if w]

    words1 = normalize(str1)
    words2 = normalize(str2)

    if not words1 or not words2:
        return 0

    match_count = 0
    temp_words2 = list(words2)
    for w in words1:
        if w in temp_words2:
            match_count += 1
            temp_words2.remove(w)

    return round((match_count / max(len(words1), len(words2))) * 100)

# --- Startup Event: Initialize Database ---
@app.on_event("startup")
def startup_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS question_sets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            set_name TEXT NOT NULL
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            qset_id INTEGER,
            question_text TEXT NOT NULL,
            ideal_answer TEXT NOT NULL,
            FOREIGN KEY (qset_id) REFERENCES question_sets (id)
        )
    ''')

    # Tracks permanent skips. The composite UNIQUE constraint isolates skips per user.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS skipped_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_id INTEGER,
            user_id TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (question_id) REFERENCES questions (id),
            UNIQUE(question_id, user_id)
        )
    ''')

    # Stores user attempts and similarity scores for the cheat sheet feature.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_id INTEGER,
            user_answer_text TEXT,
            similarity_score INTEGER,
            user_id TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (question_id) REFERENCES questions (id)
        )
    ''')

    # Tracks progression indices for the spaced repetition loop.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS app_state (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            qset_id INTEGER,
            outer_index INTEGER DEFAULT 0,
            inner_index INTEGER DEFAULT 0,
            user_id TEXT NOT NULL,
            FOREIGN KEY (qset_id) REFERENCES question_sets (id),
            UNIQUE(qset_id, user_id)
        )
    ''')

    # Seed initial global course data if the database is empty
    cursor.execute('SELECT COUNT(*) FROM question_sets')
    if cursor.fetchone()[0] == 0:
        print("Seeding initial data...")
        cursor.execute("INSERT INTO question_sets (set_name) VALUES ('IT Support Course 1')")
        cursor.execute("INSERT INTO question_sets (set_name) VALUES ('IT Support Course 2')")

        initial_questions = [
            (1, "How are a Chipset, Processor, and Motherboard different from each other?", "The Processor (CPU) is the brain that executes instructions. The Motherboard is the main circuit board connecting all components. The Chipset is the data flow management system embedded on the motherboard that controls communication between the CPU, RAM, storage, and peripherals."),
            (1, "What is a subnet mask and why is it necessary?", "A subnet mask is a 32-bit number that masks an IP address, dividing it into a network address and a host address. It is necessary for routing packets correctly by determining if a destination IP is on the local network or a remote network.")
        ]
        cursor.executemany("INSERT INTO questions (qset_id, question_text, ideal_answer) VALUES (?, ?, ?)", initial_questions)

    conn.commit()
    conn.close()


# --- API ENDPOINTS ---

@app.get("/")
async def read_index():
    file_path = os.path.join("static", "index.html")
    return FileResponse(file_path)

@app.get("/courses")
def get_courses(db: sqlite3.Connection = Depends(get_db)):
    """Retrieves a list of all available courses."""
    courses = db.execute("SELECT id, set_name FROM question_sets").fetchall()
    return [{"id": c["id"], "set_name": c["set_name"]} for c in courses]

@app.get("/courses/{course_id}/state")
def get_course_state(course_id: int, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Retrieves the user's saved progress indices for a specific course."""
    state = db.execute("SELECT outer_index, inner_index FROM app_state WHERE qset_id = ? AND user_id = ?", (course_id, user_id)).fetchone()

    if state:
        return {"outer_index": state["outer_index"], "inner_index": state["inner_index"]}

    course = db.execute("SELECT id FROM question_sets WHERE id = ?", (course_id,)).fetchone()
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")

    db.execute("INSERT INTO app_state (qset_id, outer_index, inner_index, user_id) VALUES (?, 0, 0, ?)", (course_id, user_id))
    db.commit()
    return {"outer_index": 0, "inner_index": 0}

@app.put("/courses/{course_id}/state")
def update_course_state(course_id: int, state: StateUpdate, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Persists the user's current progress indices."""
    db.execute(
        "UPDATE app_state SET outer_index = ?, inner_index = ? WHERE qset_id = ? AND user_id = ?",
        (state.outer_index, state.inner_index, course_id, user_id)
    )
    db.commit()
    return {"status": "success"}

@app.get("/courses/{course_id}/questions")
def get_course_questions(course_id: int, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Retrieves all questions for a course, flagging those permanently skipped by the user."""
    query = """
        SELECT q.id, q.question_text, q.ideal_answer,
               CASE WHEN sq.question_id IS NOT NULL THEN 1 ELSE 0 END as is_permanently_skipped
        FROM questions q
        LEFT JOIN skipped_questions sq ON q.id = sq.question_id AND sq.user_id = ?
        WHERE q.qset_id = ?
        ORDER BY q.id
    """
    questions = db.execute(query, (user_id, course_id)).fetchall()

    return [
        {
            "id": row["id"],
            "text": row["question_text"],
            "idealAnswer": row["ideal_answer"],
            "skippedPermanent": bool(row["is_permanently_skipped"])
        }
        for row in questions
    ]

@app.post("/answer")
def submit_answer(payload: AnswerSubmit, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Evaluates the user's answer against the ideal answer and records the attempt."""
    question = db.execute("SELECT ideal_answer FROM questions WHERE id = ?", (payload.question_id,)).fetchone()
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    ideal = question["ideal_answer"]
    score = calculate_similarity(payload.user_answer, ideal)
    is_correct = score >= PASS_THRESHOLD

    # Only store meaningful attempts (score > 30) and keep only the latest 4 to prevent db bloat
    if score > 30:
        cleanup_query = """
            DELETE FROM user_answers
            WHERE question_id = ? AND user_id = ?
            AND id NOT IN (
                SELECT id FROM user_answers
                WHERE question_id = ? AND user_id = ?
                ORDER BY timestamp DESC
                LIMIT 4
            )
        """
        db.execute(cleanup_query, (payload.question_id, user_id, payload.question_id, user_id))

        db.execute(
            "INSERT INTO user_answers (question_id, user_answer_text, similarity_score, user_id) VALUES (?, ?, ?, ?)",
            (payload.question_id, payload.user_answer, score, user_id)
        )
        db.commit()

    return {
        "is_correct": is_correct,
        "score": score,
        "ideal_answer": ideal
    }

@app.post("/permaskip")
def perma_skip_question(payload: PermaSkip, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Marks a question as permanently skipped for the authenticated user."""
    try:
        db.execute("INSERT INTO skipped_questions (question_id, user_id) VALUES (?, ?)", (payload.question_id, user_id))
        db.commit()
    except sqlite3.IntegrityError:
        pass # Ignore if this user already skipped it
    return {"status": "skipped"}

@app.get("/courses/{course_id}/all_questions_and_answers")
def get_all_q_and_a(course_id: int, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Compiles a study guide containing the user's historical attempts and scores."""
    query = """
        SELECT q.id, q.question_text, q.ideal_answer,
               ua.user_answer_text, ua.similarity_score, ua.timestamp
        FROM questions q
        LEFT JOIN user_answers ua ON q.id = ua.question_id AND ua.user_id = ?
        WHERE q.qset_id = ?
        ORDER BY q.id, ua.timestamp DESC
    """
    rows = db.execute(query, (user_id, course_id)).fetchall()

    result = {}
    for row in rows:
        qid = row["id"]
        if qid not in result:
            result[qid] = {
                "id": qid,
                "text": row["question_text"],
                "ideal_answer": row["ideal_answer"],
                "attempts": []
            }
        if row["user_answer_text"] is not None:
            result[qid]["attempts"].append({
                "answer": row["user_answer_text"],
                "score": row["similarity_score"],
                "timestamp": row["timestamp"]
            })

    return list(result.values())

@app.post("/courses/{course_id}/reset")
def reset_progress(course_id: int, user_id: str = Depends(get_current_user), db: sqlite3.Connection = Depends(get_db)):
    """Clears all progress, answers, and skipped states for the authenticated user in a specific course."""
    db.execute("UPDATE app_state SET outer_index = 0, inner_index = 0 WHERE qset_id = ? AND user_id = ?", (course_id, user_id))

    q_ids = [row["id"] for row in db.execute("SELECT id FROM questions WHERE qset_id = ?", (course_id,)).fetchall()]

    if q_ids:
        placeholders = ",".join("?" * len(q_ids))
        # Scope deletions strictly to the authenticated user to maintain data isolation
        db.execute(f"DELETE FROM skipped_questions WHERE question_id IN ({placeholders}) AND user_id = ?", (*q_ids, user_id))
        db.execute(f"DELETE FROM user_answers WHERE question_id IN ({placeholders}) AND user_id = ?", (*q_ids, user_id))

    db.commit()
    return {"status": "progress reset successfully"}