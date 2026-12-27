import csv
import os
import sqlite3
import tkinter as tk
from datetime import date, datetime
from tkinter import messagebox, simpledialog

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageTk

FACES_DIR = "faces"
DB_FILE = "face_data.db"
ATTENDANCE_FILE = "attendance.csv"

os.makedirs(FACES_DIR, exist_ok=True)

conn = sqlite3.connect(DB_FILE)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    department TEXT,
    email TEXT
)
""")
conn.commit()


def load_known_faces():
    encodings, ids = [], []
    for filename in os.listdir(FACES_DIR):
        if not filename.lower().endswith(".jpg"):
            continue
        try:
            pid = int(filename.split("_")[0])
        except ValueError:
            continue
        filepath = os.path.join(FACES_DIR, filename)
        image = face_recognition.load_image_file(filepath)
        enc = face_recognition.face_encodings(image)
        if enc:
            encodings.append(enc[0])
            ids.append(pid)
    return encodings, ids


def get_person_info(pid):
    cursor.execute("SELECT name, department, email FROM persons WHERE id=?", (pid,))
    row = cursor.fetchone()
    if row:
        return row[0], f"Name: {row[0]}\nDepartment: {row[1]}\nEmail: {row[2]}"
    return "Unknown", "Unknown"


def log_attendance(pid, name):
    today = date.today().isoformat()
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 3 and row[0] == str(pid) and row[2].startswith(today):
                    return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([pid, name, now])


def show_attendance():
    if not os.path.exists(ATTENDANCE_FILE):
        messagebox.showinfo("Attendance", "No attendance recorded yet.")
        return

    win = tk.Toplevel(root)
    win.title("Attendance Log")
    win.geometry("500x400")

    text = tk.Text(win, wrap=tk.WORD)
    text.pack(expand=True, fill="both", padx=10, pady=10)

    with open(ATTENDANCE_FILE, "r", encoding="utf-8") as f:
        text.insert(tk.END, "person_id, name, timestamp\n")
        text.insert(tk.END, f.read())

    def export_copy():
        with open(ATTENDANCE_FILE, "r", encoding="utf-8") as src, open(
            "attendance_copy.csv", "w", encoding="utf-8"
        ) as dst:
            dst.write(src.read())
        messagebox.showinfo("Exported", "Copied to attendance_copy.csv")

    tk.Button(win, text="Export Copy", command=export_copy, bg="lightgreen").pack(pady=5)


def save_padded_face(frame, location, filepath, pad_ratio=0.35):
    top, right, bottom, left = location
    h, w = frame.shape[:2]
    pad_y = int((bottom - top) * pad_ratio)
    pad_x = int((right - left) * pad_ratio)
    top = max(0, top - pad_y)
    left = max(0, left - pad_x)
    bottom = min(h, bottom + pad_y)
    right = min(w, right + pad_x)
    cv2.imwrite(filepath, frame[top:bottom, left:right])


def add_person():
    name = simpledialog.askstring("Name", "Enter name:")
    dept = simpledialog.askstring("Dept", "Enter department:")
    email = simpledialog.askstring("Email", "Enter email:")
    if not (name and dept and email):
        messagebox.showerror("Error", "All fields are required.")
        return

    cursor.execute(
        "INSERT INTO persons (name, department, email) VALUES (?, ?, ?)",
        (name.strip(), dept.strip(), email.strip()),
    )
    conn.commit()
    pid = cursor.lastrowid

    messagebox.showinfo("Capture Faces", "3 images will be captured. Look at the camera.")
    captured = 0
    attempts = 0
    max_attempts = 150

    while captured < 3 and attempts < max_attempts:
        attempts += 1
        ret, frame = video_capture.read()
        if not ret:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        if locs:
            filepath = os.path.join(FACES_DIR, f"{pid}_{captured + 1}.jpg")
            save_padded_face(frame, locs[0], filepath)
            captured += 1
            messagebox.showinfo("Captured", f"Captured image {captured}/3")

    if captured == 0:
        cursor.execute("DELETE FROM persons WHERE id=?", (pid,))
        conn.commit()
        messagebox.showerror("Failed", "No face detected. Please try again in better lighting.")
        return

    global known_face_encodings, known_face_ids
    known_face_encodings, known_face_ids = load_known_faces()
    messagebox.showinfo("Success", f"{name} added with {captured} image(s)!")


def update_frame():
    ret, frame = video_capture.read()
    if not ret:
        root.after(50, update_frame)
        return

    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb_small)
    encs = face_recognition.face_encodings(rgb_small, locs)

    label = "Unknown"
    info = ""

    if known_face_encodings and encs:
        for enc in encs:
            distances = face_recognition.face_distance(known_face_encodings, enc)
            best_idx = int(np.argmin(distances))
            if distances[best_idx] < 0.6:
                pid = known_face_ids[best_idx]
                person_name, info = get_person_info(pid)
                if person_name != "Unknown":
                    label = f"{person_name} (ID {pid})"
                    log_attendance(pid, person_name)
                    break

    if locs:
        t, r, b, l = locs[0]
        t, r, b, l = t * 4, r * 4, b * 4, l * 4
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.putText(
            frame, label, (l, b + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    info_label.config(text=info)
    root.after(15, update_frame)


def on_close():
    video_capture.release()
    conn.close()
    root.destroy()


root = tk.Tk()
root.title("Face Recognition System")
root.protocol("WM_DELETE_WINDOW", on_close)

video_label = tk.Label(root)
video_label.pack()

info_label = tk.Label(root, text="", font=("Arial", 14), justify="left")
info_label.pack()

tk.Button(root, text="Add New Person", command=add_person, font=("Arial", 12), bg="lightblue").pack(pady=5)
tk.Button(root, text="View Attendance", command=show_attendance, font=("Arial", 12), bg="lightyellow").pack(pady=5)

video_capture = cv2.VideoCapture(0)
known_face_encodings, known_face_ids = load_known_faces()

update_frame()
root.mainloop()
