import json
import cv2
from pathlib import Path

# ================= НАСТРОЙКИ =================
IMAGES_DIR = Path(r'C:\razm\LOCAL\coco\coco_cars_sample_')
YOLO_TXT_DIR = Path(r'c:\razm\LOCAL\pre_annotation_coco_clean\labels')
CLASS_MAP = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 
             5: 'bus', 7: 'train', 8: 'truck'}
CONF_THRESHOLD = 0.25
# =============================================

def main():
    converted = 0
    for img_path in IMAGES_DIR.glob('*.jpg'):
        img = cv2.imread(str(img_path))
        if img is None: continue
        h, w = img.shape[:2]
        
        labelme_data = {
            "version": "5.5.0", "flags": {}, "shapes": [],
            "imagePath": img_path.name, "imageData": None,
            "imageHeight": h, "imageWidth": w
        }
        
        txt_path = YOLO_TXT_DIR / f'{img_path.stem}.txt'
        if txt_path.exists():
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        conf = float(parts[5]) if len(parts) == 6 else 1.0
                        
                        if conf < CONF_THRESHOLD: continue
                        
                        xc, yc, bw, bh = map(float, parts[1:5])
                        x1 = (xc - bw/2) * w
                        y1 = (yc - bh/2) * h
                        x2 = (xc + bw/2) * w
                        y2 = (yc + bh/2) * h
                        
                        labelme_data['shapes'].append({
                            "label": CLASS_MAP.get(class_id, f"class_{class_id}"),
                            "points": [[x1, y1], [x2, y2]],
                            "group_id": None, "description": "",
                            "shape_type": "rectangle", "flags": {}
                        })
        
        json_path = IMAGES_DIR / f'{img_path.stem}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(labelme_data, f, indent=2)
            
        if labelme_data['shapes']: converted += 1

    print(f"✅ AI-рамки добавлены в {converted} файлов")

if __name__ == "__main__":
    main()