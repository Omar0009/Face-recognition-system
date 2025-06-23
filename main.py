import os
import cv2
import face_recognition
import sqlite3
import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk
import csv
from datetime import datetime, date

# Create faces folder
os.makedirs("faces", exist_ok=True)

# Connect SQLite database
conn = sqlite3.connect('face_data.db')
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS persons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    department TEXT,
    email TEXT
)
''')
conn.commit()

# Load all known faces
def load_known_faces():
    encodings, ids = [], []
    for filename in os.listdir("faces"):
        if filename.endswith(".jpg"):
            filepath = os.path.join("faces", filename)
            image = face_recognition.load_image_file(filepath)
            enc = face_recognition.face_encodings(image)
            if enc:
                encodings.append(enc[0])
                ids.append(int(filename.split("_")[0]))
    return encodings, ids

# Get person info by ID
def get_person_info(pid):
    cursor.execute("SELECT name, department, email FROM persons WHERE id=?", (pid,))
    row = cursor.fetchone()
    if row:
        return f"Name: {row[0]}\nDepartment: {row[1]}\nEmail: {row[2]}"
    return "Unknown"

# Log attendance
def log_attendance(pid, name):
    today = date.today().isoformat()
    file = "attendance.csv"
    if os.path.exists(file):
        with open(file, "r") as f:
            for row in csv.reader(f):
                if len(row) >= 3 and row[0] == str(pid) and row[2].startswith(today):
                    return
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(file, "a", newline="") as f:
        csv.writer(f).writerow([pid, name, now])

# View attendance log
def show_attendance():
    if not os.path.exists("attendance.csv"):
        messagebox.showinfo("Attendance", "No attendance recorded yet.")
        return
    win = tk.Toplevel(root)
    win.title("📋 Attendance Log")
    win.geometry("500x400")
    text = tk.Text(win, wrap=tk.WORD)
    text.pack(expand=True, fill='both', padx=10, pady=10)
    with open("attendance.csv", "r") as f:
        lines = f.readlines()
        text.insert(tk.END, "person_id, name, timestamp\n")
        for line in lines:
            text.insert(tk.END, line)
    def export_copy():
        with open("attendance.csv", "r") as f, open("attendance_copy.csv", "w") as c:
            c.write(f.read())
        messagebox.showinfo("Exported", "Copied to attendance_copy.csv")
    tk.Button(win, text="💾 Export Copy", command=export_copy, bg="lightgreen").pack(pady=5)

# Add new person GUI
def add_person():
    name = simpledialog.askstring("Name", "Enter name:")
    dept = simpledialog.askstring("Dept", "Enter department:")
    email = simpledialog.askstring("Email", "Enter email:")
    if not (name and dept and email):
        messagebox.showerror("Error", "All fields required.")
        return
    cursor.execute("INSERT INTO persons (name, department, email) VALUES (?, ?, ?)", (name, dept, email))
    conn.commit()
    pid = cursor.lastrowid
    messagebox.showinfo("Capture Faces", "3 images will be captured. Look at the camera.")
    captured = 0
    while captured < 3:
        ret, frame = video_capture.read()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb)
        if locs:
            top, right, bottom, left = locs[0]
            face = frame[top:bottom, left:right]
            cv2.imwrite(f"faces/{pid}_{captured+1}.jpg", face)
            captured += 1
            messagebox.showinfo("Captured", f"Captured image {captured}")
    global known_face_encodings, known_face_ids
    known_face_encodings, known_face_ids = load_known_faces()
    messagebox.showinfo("Success", f"{name} added!")

# GUI Setup
root = tk.Tk()
root.title("Face Recognition System")

video_label = tk.Label(root)
video_label.pack()

info_label = tk.Label(root, text="", font=("Arial", 14), justify="left")
info_label.pack()

video_capture = cv2.VideoCapture(0)
current_frame = None
known_face_encodings, known_face_ids = load_known_faces()

# Main update loop
def update_frame():
    global current_frame
    ret, frame = video_capture.read()
    if not ret:
        return
    current_frame = frame.copy()
    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = small[:, :, ::-1]
    locs = face_recognition.face_locations(rgb_small)
    encs = face_recognition.face_encodings(rgb_small, locs)
    name = "Unknown"
    info = ""
    for enc in encs:
        matches = face_recognition.compare_faces(known_face_encodings, enc)
        if True in matches:
            idx = matches.index(True)
            pid = known_face_ids[idx]
            info = get_person_info(pid)
            name_only = info.split('\n')[0].replace("Name: ", "")
            name = f"{name_only} (ID {pid})"
            log_attendance(pid, name_only)
            break
    if locs:
        t, r, b, l = locs[0]
        t, r, b, l = t*4, r*4, b*4, l*4
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.putText(frame, name, (l, b + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    info_label.config(text=info)
    root.after(10, update_frame)

# Buttons
tk.Button(root, text="➕ Add New Person", command=add_person, font=("Arial", 12), bg="lightblue").pack(pady=5)
tk.Button(root, text="📋 View Attendance", command=show_attendance, font=("Arial", 12), bg="lightyellow").pack(pady=5)

# Start loop
update_frame()
root.mainloop()
video_capture.release()
