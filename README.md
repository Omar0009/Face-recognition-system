# Face Recognition Attendance System

A desktop face recognition and attendance logging application built with Python, OpenCV, `face_recognition`, Tkinter, and SQLite.

## Features
- Real-time webcam face detection and recognition
- Add new people via GUI (captures 3 face samples and stores name, department, and email in SQLite)
- Automatic daily attendance logging to `attendance.csv` (deduplicated per person per day)
- In-app attendance viewer with one-click CSV export (`attendance_copy.csv`)

## Setup
```bash
pip install -r requirements.txt
python main.py
