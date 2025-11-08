from ultralytics import YOLO
import os

# -----------------------------
# 1️⃣ โหลดโมเดลที่เทรนเสร็จแล้ว
# -----------------------------
model_path = r"C:\Users\kornp\OneDrive\Desktop\PJ\runs\detect\acne_detection_v113\weights\best.pt"
model = YOLO(model_path)

# -----------------------------
# 2️⃣ ระบุแหล่งภาพที่จะใช้ทดสอบ
# -----------------------------
source = "ACNE_DATA/TEST/test01.jpg"

# -----------------------------
# 3️⃣ รันการทำนาย (Prediction)
# -----------------------------
results = model.predict(
    source=source,
    conf=0.25,
    show=True,
    save=True
)

# -----------------------------
# 4️⃣ แสดง path ของผลลัพธ์
# -----------------------------
output_dir = os.path.join("runs", "detect")
print(f"\n✅ Prediction completed! Results are saved in: {output_dir}")
