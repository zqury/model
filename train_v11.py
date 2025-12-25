from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# imgsz=640, batch=64 -> VMEM: ~8.4
results = model.train(data="datasets_3/data.yaml", epochs=150, imgsz=640, batch=64, patience=15)