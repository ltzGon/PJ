from ultralytics import YOLO

# โหลดโมเดลที่เทรนเสร็จแล้ว
model = YOLO(r"C:\Users\kornp\OneDrive\Desktop\PJ\runs\detect\acne_detection_v113\weights\best.pt")

# Export โมเดลเป็น TensorFlow Lite (เหมาะกับมือถือ)
model.export(format="tflite")
