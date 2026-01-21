# backend/main.py
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
import models
from database import engine, get_db
import google.generativeai as genai
import os
from fastapi.responses import FileResponse

from pdf_generator import create_student_pdf    # <--- The missing line!


# 1. Create Tables automatically
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Smart Lecture Monitor API")

# --- Pydantic Models (Validation) ---
class LogCreate(BaseModel):
    student_id: str
    status: str
    emotion: str
    confidence: float
    ear_value: float

class BatchLogs(BaseModel):
    lecture_id: int
    logs: List[LogCreate]

# --- Endpoints ---
# backend/main.py

class LectureCreate(BaseModel):
    course_name: str
    professor_name: str
    topic: str
    room_id: str

@app.post("/lectures/start")
def start_lecture(data: LectureCreate, db: Session = Depends(get_db)):
    # Check if this room is already busy!
    active = db.query(models.Lecture).filter(
        models.Lecture.room_id == data.room_id, 
        models.Lecture.is_active == True
    ).first()
    
    if active:
        raise HTTPException(status_code=400, detail=f"Room {data.room_id} is already busy with Lecture #{active.id}!")

    new_lecture = models.Lecture(
        course_name=data.course_name,
        professor_name=data.professor_name,
        topic=data.topic,
        room_id=data.room_id, # <--- Save it
        is_active=True
    )
    db.add(new_lecture)
    db.commit()
    db.refresh(new_lecture)
    return {"id": new_lecture.id}

@app.post("/attendance/batch")
def log_batch(batch: BatchLogs, db: Session = Depends(get_db)):
    """Receives a list of student statuses from the AI"""
    # 1. Check if lecture exists
    lecture = db.query(models.Lecture).filter(models.Lecture.id == batch.lecture_id).first()
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found")

    # 2. Bulk Insert (Much faster than loop)
    db_logs = []
    for log in batch.logs:
        # Create student if not exists (Auto-enrollment for demo)
        student = db.query(models.Student).filter(models.Student.id == log.student_id).first()
        if not student:
            new_student = models.Student(id=log.student_id, name=f"Student {log.student_id}")
            db.add(new_student)
            db.commit() # Commit needed to satisfy foreign key below

        db_logs.append(models.AttendanceLog(
            lecture_id=batch.lecture_id,
            student_id=log.student_id,
            status=log.status,
            emotion=log.emotion,
            confidence=log.confidence,
            ear_value=log.ear_value,
            timestamp=datetime.utcnow()
        ))
    
    db.add_all(db_logs)
    db.commit()
    return {"status": "success", "inserted": len(db_logs)}

@app.get("/lectures/{lecture_id}/stats")
def get_live_stats(lecture_id: int, db: Session = Depends(get_db)):
    """Returns the state of the room in the MOST RECENT update only"""
    
    # 1. Find the timestamp of the very last batch received
    last_entry = db.query(models.AttendanceLog.timestamp)\
        .filter(models.AttendanceLog.lecture_id == lecture_id)\
        .order_by(models.AttendanceLog.timestamp.desc())\
        .first()

    if not last_entry:
        return {"total_present": 0, "current_sleeping": 0}

    last_timestamp = last_entry[0]

    # 2. Get only the logs that match this latest timestamp
    current_logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.lecture_id == lecture_id,
        models.AttendanceLog.timestamp == last_timestamp
    ).all()
    
    # 3. Calculate metrics for NOW
    total_present = len(current_logs)
    sleeping = sum(1 for l in current_logs if l.status == "SLEEPING")
    
    return {
        "lecture_id": lecture_id,
        "total_present": total_present,
        "current_sleeping": sleeping,
        "last_update": last_timestamp
    }


from sqlalchemy import func

@app.get("/lectures/{lecture_id}/chart-data")
def get_chart_data(lecture_id: int, db: Session = Depends(get_db)):
    """Aggregates emotions for the Pie Chart"""
    
    # SQL: SELECT emotion, COUNT(*) FROM attendance_logs WHERE lecture_id=1 GROUP BY emotion
    results = db.query(
        models.AttendanceLog.emotion, 
        func.count(models.AttendanceLog.id)
    ).filter(
        models.AttendanceLog.lecture_id == lecture_id
    ).group_by(
        models.AttendanceLog.emotion
    ).all()
    
    # Format: {"Happy": 10, "Sad": 2}
    emotion_counts = {r[0]: r[1] for r in results if r[0]}
    
    # SQL: Calculate Sleep Percentage over time (Simple version)
    total_logs = db.query(models.AttendanceLog).filter(models.AttendanceLog.lecture_id == lecture_id).count()
    sleep_logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.lecture_id == lecture_id,
        models.AttendanceLog.status == "SLEEPING"
    ).count()
    
    return {
        "emotions": emotion_counts,
        "sleep_pct": round((sleep_logs / total_logs * 100), 1) if total_logs > 0 else 0
    }


@app.get("/lectures/{lecture_id}/history")
def get_history(lecture_id: int, db: Session = Depends(get_db)):
    """Returns time-series data for the Line Chart"""
    
    # fetch all logs for this lecture ordered by time
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.lecture_id == lecture_id
    ).order_by(models.AttendanceLog.timestamp).all()
    
    if not logs:
        return []

    # Process in Python: Group by Timestamp
    # Result structure: [{"time": "10:00:01", "sleeping": 1, "distracted": 0}, ...]
    data_points = {}
    
    for log in logs:
        ts_str = log.timestamp.strftime("%H:%M:%S")
        if ts_str not in data_points:
            data_points[ts_str] = {"time": ts_str, "sleeping": 0, "happy": 0}
        
        if log.status == "SLEEPING":
            data_points[ts_str]["sleeping"] += 1
        if log.emotion == "Happy":
            data_points[ts_str]["happy"] += 1
            
    return list(data_points.values())

@app.get("/students")
def get_all_students(db: Session = Depends(get_db)):
    """List all students for the dropdown menu"""
    return db.query(models.Student).all()

@app.get("/students/{student_id}/report")
def get_student_report(student_id: str, db: Session = Depends(get_db)):
    """Calculates attendance and average attention for one student"""
    
    # 1. Get all logs for this student
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.student_id == student_id
    ).all()
    
    if not logs:
        return {"error": "No data found for this student"}

    # 2. Calculate Stats
    total_samples = len(logs)
    sleep_samples = sum(1 for l in logs if l.status == "SLEEPING")
    
    # Attendance Score: (1 - %Sleeping) * 100
    attention_score = round(((total_samples - sleep_samples) / total_samples) * 100, 1)
    
    # 3. Get Emotion Breakdown
    emotions = {}
    for l in logs:
        if l.emotion:
            emotions[l.emotion] = emotions.get(l.emotion, 0) + 1

    return {
        "student_id": student_id,
        "total_lectures_attended": db.query(models.AttendanceLog.lecture_id)
                                     .filter(models.AttendanceLog.student_id == student_id)
                                     .distinct().count(),
        "attention_score": attention_score,
        "emotion_profile": emotions
    }


@app.get("/setup/options")
def get_setup_options(db: Session = Depends(get_db)):
    """Returns unique Courses and Professors from history to populate Dropdowns"""
    # Get unique course names
    courses = db.query(models.Lecture.course_name).distinct().all()
    # Get unique professor names
    profs = db.query(models.Lecture.professor_name).distinct().all()
    
    return {
        "courses": [c[0] for c in courses if c[0]],
        "professors": [p[0] for p in profs if p[0]]
    }


@app.get("/lectures/active")
def get_active_lecture(room_id: str, db: Session = Depends(get_db)): # <--- Require Room ID
    """Finds the active lecture running in THIS specific room"""
    lecture = db.query(models.Lecture)\
        .filter(models.Lecture.is_active == True)\
        .filter(models.Lecture.room_id == room_id)\
        .order_by(models.Lecture.id.desc())\
        .first()
    
    if lecture:
        return {"id": lecture.id, "topic": lecture.topic, "course": lecture.course_name}
    return {"id": None}


@app.get("/stats/active-students")
def get_active_students(db: Session = Depends(get_db)):
    """Returns a list of student IDs that have valid attendance logs"""
    # Query: SELECT DISTINCT student_id FROM attendance_logs
    students = db.query(models.AttendanceLog.student_id).distinct().all()
    # Flatten list: [('Ahmed',), ('Sara',)] -> ['Ahmed', 'Sara']
    return [s[0] for s in students if s[0]]


@app.get("/students/{student_id}/report")
def get_student_report(student_id: str, db: Session = Depends(get_db)):
    """Calculates report based on EXACT ID string match"""
    
    # 1. Get logs
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.student_id == student_id
    ).all()
    
    if not logs:
        return {"error": "No data found"}

    total_samples = len(logs)
    sleep_samples = sum(1 for l in logs if l.status == "SLEEPING")
    
    # Simple score calculation
    attention_score = round(((total_samples - sleep_samples) / total_samples) * 100, 1) if total_samples > 0 else 0
    
    # Emotion counts
    emotions = {}
    for l in logs:
        if l.emotion:
            emotions[l.emotion] = emotions.get(l.emotion, 0) + 1

    return {
        "student_id": student_id,
        "total_lectures_attended": db.query(models.AttendanceLog.lecture_id)
                                     .filter(models.AttendanceLog.student_id == student_id)
                                     .distinct().count(),
        "total_sleep_events": sleep_samples,
        "attention_score": attention_score,
        "emotion_profile": emotions
    }


# backend/main.py

@app.get("/lectures/{lecture_id}/attendance-sheet")
def get_attendance_sheet(lecture_id: int, db: Session = Depends(get_db)):
    
    # 1. Get Lecture Info
    lecture = db.query(models.Lecture).filter(models.Lecture.id == lecture_id).first()
    if not lecture: return []
    
    # 2. Get ONLY Students Enrolled in this Course
    # SQL equivalent: SELECT * FROM students JOIN enrollments ON ... WHERE course_name = 'CSE401'
    enrolled_students = db.query(models.Student).join(models.Enrollment)\
        .filter(models.Enrollment.course_name == lecture.course_name)\
        .all()
    
    # 3. Get Logs
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.lecture_id == lecture_id
    ).all()
    
    # ... (The rest of the grouping/logic remains the same) ...
    
    logs_by_student = {}
    for log in logs:
        if log.student_id not in logs_by_student:
            logs_by_student[log.student_id] = []
        logs_by_student[log.student_id].append(log)

    attendance_sheet = []
    start_time = lecture.start_time

    # 4. Iterate ONLY over Enrolled Students
    for student in enrolled_students:
        student_logs = logs_by_student.get(student.id)
        
        if not student_logs:
            # ABSENT Logic
            attendance_sheet.append({
                "Student ID": student.id,
                "Name": student.name,
                "Status": "Absent",
                "Arrival Time": "-",
                "Last Seen": "-",
                "Attention %": "0%",
                "Sleep Events": 0
            })
        else:
            # PRESENT Logic (Same as before)
            student_logs.sort(key=lambda x: x.timestamp)
            first_seen = student_logs[0].timestamp
            last_seen = student_logs[-1].timestamp
            
            total_count = len(student_logs)
            sleep_count = sum(1 for l in student_logs if l.status == "SLEEPING")
            attention_score = int(((total_count - sleep_count) / total_count) * 100)
            
            status = "Present"
            if (first_seen - start_time).total_seconds() > 600:
                status = "Late"

            attendance_sheet.append({
                "Student ID": student.id,
                "Name": student.name,
                "Status": status,
                "Arrival Time": first_seen.strftime("%H:%M:%S"),
                "Last Seen": last_seen.strftime("%H:%M:%S"),
                "Attention %": f"{attention_score}%",
                "Sleep Events": sleep_count
            })
            
    return attendance_sheet


@app.post("/lectures/{lecture_id}/end")
def end_lecture(lecture_id: int, db: Session = Depends(get_db)):
    lecture = db.query(models.Lecture).filter(models.Lecture.id == lecture_id).first()
    if not lecture:
        raise HTTPException(status_code=404, detail="Lecture not found")
    
    lecture.is_active = False # Stop the session
    lecture.end_time = datetime.utcnow()
    db.commit()
    return {"message": "Lecture ended successfully"}

@app.get("/lectures/{lecture_id}/timeline")
def get_lecture_timeline(lecture_id: int, db: Session = Depends(get_db)):
    """Returns minute-by-minute attention scores"""
    
    # 1. Get all logs sorted by time
    logs = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.lecture_id == lecture_id
    ).order_by(models.AttendanceLog.timestamp).all()
    
    if not logs:
        return []

    # 2. Group by Minute (e.g., "10:05", "10:06")
    timeline = {}
    
    for log in logs:
        # Format: "HH:MM"
        minute_key = log.timestamp.strftime("%H:%M")
        
        if minute_key not in timeline:
            timeline[minute_key] = {"total": 0, "sleep": 0}
            
        timeline[minute_key]["total"] += 1
        if log.status == "SLEEPING":
            timeline[minute_key]["sleep"] += 1

    # 3. Calculate Score per Minute
    result = []
    for time_str, counts in timeline.items():
        # Score = (Active / Total) * 100
        score = int(((counts["total"] - counts["sleep"]) / counts["total"]) * 100)
        
        result.append({
            "time": time_str,
            "attention_score": score,
            "student_count": counts["total"] # Useful context
        })
        
    return result


@app.get("/courses/{course_name}/analytics")
def get_course_analytics(course_name: str, db: Session = Depends(get_db)):
    """Returns trends for ALL lectures within a specific course"""
    
    # 1. Get all lectures for this course, sorted by ID (time)
    lectures = db.query(models.Lecture).filter(
        models.Lecture.course_name == course_name
    ).order_by(models.Lecture.id).all()
    
    if not lectures:
        return []

    results = []
    
    # 2. Iterate through each lecture to build the trend line
    for lec in lectures:
        # Get all logs for this specific lecture
        logs = db.query(models.AttendanceLog).filter(
            models.AttendanceLog.lecture_id == lec.id
        ).all()
        
        if not logs:
            continue # Skip empty lectures
            
        # A. Calculate Average Attention
        total_logs = len(logs)
        sleep_logs = sum(1 for l in logs if l.status == "SLEEPING")
        avg_attention = int(((total_logs - sleep_logs) / total_logs) * 100) if total_logs > 0 else 0
        
        # B. Calculate Attendance Count (Unique Students)
        unique_students = len(set(l.student_id for l in logs))
        
        # C. Add to trend data
        results.append({
            "lecture_id": lec.id,
            "topic": lec.topic if lec.topic else f"Lecture {lec.id}",
            "date": lec.start_time.strftime("%Y-%m-%d"),
            "attention_score": avg_attention,
            "student_count": unique_students
        })
        
    return results




# --- CONFIGURATION ---
# In a real app, use environment variables. For demo, paste key here.
GEMINI_API_KEY = "AIzaSyATtZxPZuzYsra_3kW-cC50xKs7uJ2Q9dc" 

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-2.5-flash')

@app.post("/students/{student_id}/generate-ai-report")
def generate_ai_report(student_id: str, db: Session = Depends(get_db)):
    """Sends student stats to Gemini and gets a text summary"""
    
    # 1. Gather Data (Re-using logic from report endpoint)
    logs = db.query(models.AttendanceLog).filter(models.AttendanceLog.student_id == student_id).all()
    
    if not logs:
        return {"summary": "No data available for analysis."}

    total = len(logs)
    sleep = sum(1 for l in logs if l.status == "SLEEPING")
    attention = int(((total - sleep) / total) * 100)
    
    # Get dominant emotion
    emotions = [l.emotion for l in logs if l.emotion]
    dominant_emotion = max(set(emotions), key=emotions.count) if emotions else "Unknown"
    
    # 2. Construct the Prompt
    prompt = f"""
    You are an expert Academic Advisor at a university.
    Analyze the following performance data for student ID {student_id}:
    - Attention Score: {attention}% (Anything below 70% is concerning)
    - Sleep Incidents: {sleep} times (High sleep indicates fatigue or disinterest)
    - Dominant Emotion: {dominant_emotion}
    
    Write a formal, short report (max 100 words). 
    1. Summarize their engagement level.
    2. Suggest 1 specific action for the professor.
    3. Keep the tone professional and constructive.
    """
    
    # 3. Call Gemini
    try:
        response = model.generate_content(prompt)
        return {"summary": response.text}
    except Exception as e:
        return {"summary": f"AI Error: {str(e)}"}



@app.get("/students/{student_id}/download-pdf")
def download_pdf(student_id: str, ai_summary: str = "No AI analysis provided.", db: Session = Depends(get_db)):
    """Generates and returns a PDF file"""
    
    # 1. Fetch Data
    student = db.query(models.Student).filter(models.Student.id == student_id).first()
    logs = db.query(models.AttendanceLog).filter(models.AttendanceLog.student_id == student_id).all()
    
    if not student or not logs:
        raise HTTPException(status_code=404, detail="Student data not found")
        
    # 2. Calculate Stats
    total_logs = len(logs)
    sleep_logs = sum(1 for l in logs if l.status == "SLEEPING")
    attention = int(((total_logs - sleep_logs) / total_logs) * 100) if total_logs > 0 else 0
    
    lecture_count = db.query(models.AttendanceLog.lecture_id)\
                      .filter(models.AttendanceLog.student_id == student_id)\
                      .distinct().count()

    # 3. Prepare Data Dict
    data = {
        "name": student.name,
        "id": student.id,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "attention_score": attention,
        "sleep_count": sleep_logs,
        "total_lectures": "Unknown", # You can query total course lectures if needed
        "attended_lectures": lecture_count
    }
    
    # 4. Generate PDF
    filename = f"Report_{student_id}.pdf"
    create_student_pdf(data, ai_summary, filename)
    
    # 5. Return File
    return FileResponse(filename, media_type='application/pdf', filename=filename)