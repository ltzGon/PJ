from ultralytics import YOLO

# โหลดโมเดล YOLOv11
model = YOLO("yolo11n.pt")  # หรือ "yolo11s.pt"

# เทรนโมเดล
model.train(
    data="ACNE_DATA/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    name="acne_detection_v11"
)
