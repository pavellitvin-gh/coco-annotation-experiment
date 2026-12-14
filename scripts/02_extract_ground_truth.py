import json
from pathlib import Path

# ================= НАСТРОЙКИ =================
COCO_JSON = Path(r'C:\razm\LOCAL\coco\instances_val2017.json')
IMAGES_DIR = Path(r'c:\razm\LOCAL\coco\coco_cars_sample')
OUTPUT_JSON = Path(r'C:\razm\LOCAL\coco\coco_ground_truth.json')
# =============================================

def main():
    with open(COCO_JSON, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    file_to_id = {img['file_name']: img['id'] for img in coco['images']}
    gt_per_image = {}

    for img_file in IMAGES_DIR.glob('*.jpg'):
        img_id = file_to_id.get(img_file.name)
        if img_id is None:
            continue
        
        # Берем только класс car (id=3)
        anns = [a for a in coco['annotations'] 
                if a['image_id'] == img_id and a['category_id'] == 3]
        
        if anns:
            gt_per_image[img_file.stem] = anns

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(gt_per_image, f, indent=2)

    print(f"✅ Ground truth сохранен для {len(gt_per_image)} изображений")
    print(f"   Всего объектов car: {sum(len(v) for v in gt_per_image.values())}")

if __name__ == "__main__":
    main()