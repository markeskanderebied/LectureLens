# backend/models.py
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from datetime import datetime
from database import Base

class Student(Base):
    __tablename__ = "students"
    
    id = Column(String, primary_key=True, index=True) # e.g., "20200123"
    name = Column(String)
    email = Column(String, nullable=True)
    # Storing encoding as bytes for now (Simpler than pgvector for Day 1)
    face_encoding = Column(String, nullable=True) 

class Lecture(Base):
    __tablename__ = "lectures"
    
    id = Column(Integer, primary_key=True, index=True)
    course_name = Column(String)  # e.g. "CSE401"
    professor_name = Column(String) # <--- NEW
    topic = Column(String)          # <--- NEW
    start_time = Column(DateTime, default=datetime.utcnow)
    end_time = Column(DateTime, nullable=True)
    is_active = Column(Boolean, default=True)
    room_id = Column(String)

class AttendanceLog(Base):
    __tablename__ = "attendance_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    lecture_id = Column(Integer, ForeignKey("lectures.id"), index=True)
    student_id = Column(String, ForeignKey("students.id"), index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    
    status = Column(String)  # 'Present', 'Sleeping', 'Absent'
    emotion = Column(String) # 'Happy', 'Neutral'
    confidence = Column(Float)
    ear_value = Column(Float) # Eye Aspect Ratio (For reports)

    # Relationships (Optional but useful)
    student = relationship("Student")
    lecture = relationship("Lecture")

class Enrollment(Base):
    __tablename__ = "enrollments"
    
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(String, ForeignKey("students.id"))
    course_name = Column(String) # Linking by name for simplicity in this prototype
