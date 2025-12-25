from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# imgsz=640, batch=64 -> VMEM: ~7.4GB
results = model.train(data="datasets_3/data.yaml", epochs=150, imgsz=640, batch=64, patience=15)