import json
import random
import shutil
from pathlib import Path

# ================= НАСТРОЙКИ =================
COCO_JSON = Path(r'C:\razm\LOCAL\coco\instances_val2017.json')
IMAGES_DIR = Path(r'c:\razm\LOCAL\coco\val2017')
OUTPUT_DIR = Path(r'c:\razm\LOCAL\coco\coco_cars_sample')
NUM_SAMPLES = 30  # Сколько картинок скопировать
# =============================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(COCO_JSON, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    # Ищем изображения с классом car (ID = 3)
    car_images = set()
    for ann in coco['annotations']:
        if ann['category_id'] == 3:
            car_images.add(ann['image_id'])

    print(f"🚗 Найдено изображений с автомобилями в COCO: {len(car_images)}")

    id_to_file = {img['id']: img['file_name'] for img in coco['images']}
    
    sample_ids = random.sample(list(car_images), min(NUM_SAMPLES, len(car_images)))

    copied = 0
    for img_id in sample_ids:
        src = IMAGES_DIR / id_to_file[img_id]
        if src.exists():
            shutil.copy(src, OUTPUT_DIR / src.name)
            copied += 1

    print(f"✅ Скопировано {copied} изображений в {OUTPUT_DIR}")

if __name__ == "__main__":
    main()