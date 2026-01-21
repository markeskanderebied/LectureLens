# backend/seed.py
from sqlalchemy.orm import Session
from database import SessionLocal, engine
import models
import random

# 1. Create Tables
models.Base.metadata.create_all(bind=engine)

def seed_data():
    db = SessionLocal()
    print("🌱 Seeding Database...")

    # --- 1. SEED STUDENTS (Your Real List) ---
    students_data = [
        # Real Students
        {"id": "120210006", "name": "jana_emad", "email": "jana.hamdi@ejust.edu.eg"},
        {"id": "120210014", "name": "kareem_tarek", "email": "kareem.tarek@ejust.edu.eg"},
        {"id": "120210018", "name": "Mark Eskadner", "email": "mark.eskander@ejust.edu.eg"},
        {"id": "120210021", "name": "Abdelrahman Salah", "email": "abdelhrman.salah@ejust.edu.eg"},
        {"id": "120210060", "name": "Razan Kenawy", "email": "razan.kenawy@ejust.edu.eg"},
        {"id": "120210061", "name": "Nour Kelij", "email": "nour.kelij@ejust.edu.eg"},
        # Dummy Students (Kept these for variety)
        {"id": "2020007", "name": "Nour El-Din", "email": "nour@uni.edu"},
        {"id": "2020008", "name": "Hana Mostafa", "email": "hana@uni.edu"},
        {"id": "2020009", "name": "Kareem Samy", "email": "kareem@uni.edu"},
        {"id": "2020010", "name": "Layla Ibrahim", "email": "layla@uni.edu"},
    ]

    for s in students_data:
        exists = db.query(models.Student).filter_by(id=s["id"]).first()
        if not exists:
            new_student = models.Student(
                id=s["id"], 
                name=s["name"], 
                email=s["email"]
            )
            db.add(new_student)
    
    db.commit()
    print(f"✅ Added {len(students_data)} Students.")

    # --- 2. SEED LECTURES (HISTORY) ---
    courses = ["CSE401 - AI", "CSE302 - OS", "MTH201 - Math"]
    profs = ["Dr. Hosam", "Dr. Ramy", "Dr. Ahmed"]
    
    count = db.query(models.Lecture).count()
    if count == 0:
        print("⏳ Generating historical lecture data...")
        for i in range(5):
            course = random.choice(courses)
            lecture = models.Lecture(
                course_name=course,
                professor_name=random.choice(profs),
                topic=f"Chapter {i+1}: Introduction to {course.split('-')[1]}",
                is_active=False
            )
            db.add(lecture)
            db.commit() # Commit to get the ID
            
            # Add fake attendance logs for history
            for student in students_data:
                # 80% chance they attended this old lecture
                if random.random() > 0.2: 
                    status = "SLEEPING" if random.random() < 0.1 else "Present"
                    emotion = random.choice(["Happy", "Neutral", "Neutral", "Bored"])
                    
                    log = models.AttendanceLog(
                        lecture_id=lecture.id,
                        student_id=student["id"],
                        status=status,
                        emotion=emotion,
                        confidence=0.98,
                        ear_value=0.25
                    )
                    db.add(log)
        db.commit()
        print("✅ Added 5 Historical Lectures.")
    else:
        print("ℹ️ Lectures already exist. Skipping.")


    # --- 3. SEED ENROLLMENTS (FIXED) ---
    print("📝 Enrolling students in courses...")
    
    # FIXED LOGIC: We map the *Real IDs* from above to the courses.
    # No more "2020001" errors!
    
    enrollments = [
        # AI Course: Takes mostly the "Real" students
        ("CSE401 - AI", ["120210006", "120210014", "120210018", "120210021", "120210060", "120210061"]),
        
        # OS Course: Takes a mix
        ("CSE302 - OS", ["120210006", "120210014", "120210018", "120210021", "120210060", "120210061"]),
        
        # Math Course: Takes the rest
        ("MTH201 - Math", ["120210006", "120210014", "120210018", "120210021", "120210060", "120210061"])
    ]

    for course, student_ids in enrollments:
        for sid in student_ids:
            # Check if enrolled
            exists = db.query(models.Enrollment).filter_by(student_id=sid, course_name=course).first()
            if not exists:
                db.add(models.Enrollment(student_id=sid, course_name=course))
    
    db.commit()
    print("✅ Enrollments Complete.")

    db.close()
    print("🎉 Database Seeding Complete!")

if __name__ == "__main__":
    seed_data()