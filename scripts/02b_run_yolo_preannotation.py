from ultralytics import YOLO
from pathlib import Path

# ================= НАСТРОЙКИ =================
IMAGES_DIR = Path(r'C:\razm\LOCAL\coco\coco_cars_sample_')
OUTPUT_PROJECT = Path(r'C:\razm\LOCAL')
OUTPUT_NAME = 'pre_annotation_coco_clean'
# =============================================

def main():
    print("🤖 Запуск AI-преаннотации (YOLOv8n)...")
    
    # Используем стандартную модель, обученную на COCO
    model = YOLO('yolov8n.pt') 
    
    results = model.predict(
        source=str(IMAGES_DIR), 
        save_txt=True,
        save_conf=True,
        project=str(OUTPUT_PROJECT),
        name=OUTPUT_NAME,
        exist_ok=False,
        conf=0.25,
        imgsz=640,
        classes=[2, 5, 7, 8]  # car, bus, train, truck
    )
    
    print(f"✅ AI-рамки сохранены в: {OUTPUT_PROJECT / OUTPUT_NAME / 'labels'}")

if __name__ == "__main__":
    main()