import matplotlib.pyplot as plt
import cv2
import numpy as np
import json
from pathlib import Path

# ================= НАСТРОЙКИ =================
IMAGES_DIR = Path(r'C:\razm\LOCAL\coco\coco_cars_sample_')
GT_JSON = Path(r'C:\razm\LOCAL\coco\coco_ground_truth.json')
OUTPUT_IMG = Path(r'C:\razm\portfolio_coco_comparison.png')
# =============================================

def main():
    # Берем первое попавшееся изображение с разметкой
    json_files = list(IMAGES_DIR.glob('*.json'))
    if not json_files:
        print("❌ JSON файлы не найдены!")
        return
        
    json_file = json_files[0]
    img_name = json_file.stem
    img_path = IMAGES_DIR / f'{img_name}.jpg'
    
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    
    with open(GT_JSON, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)
    with open(json_file, 'r', encoding='utf-8') as f:
        my_data = json.load(f)

    img_coco = img.copy()
    for ann in gt_data.get(img_name, []):
        if 'bbox' in ann:
            x, y, w, h = ann['bbox']
            cv2.rectangle(img_coco, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 3)
            cv2.putText(img_coco, 'COCO', (int(x), int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    img_mine = img.copy()
    for shape in my_data['shapes']:
        pts = np.array(shape['points'], dtype=np.int32)
        cv2.polylines(img_mine, [pts], True, (255, 0, 0), 3)
        cv2.putText(img_mine, shape['label'], (pts[0][0], pts[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    img_both = img.copy()
    for ann in gt_data.get(img_name, []):
        if 'bbox' in ann:
            x, y, w, h = ann['bbox']
            cv2.rectangle(img_both, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
    for shape in my_data['shapes']:
        pts = np.array(shape['points'], dtype=np.int32)
        cv2.polylines(img_both, [pts], True, (255, 0, 0), 2)

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    axes[0].imshow(img_coco); axes[0].set_title("COCO Ground Truth (зеленый)"); axes[0].axis('off')
    axes[1].imshow(img_mine); axes[1].set_title("Ваша разметка (красный)"); axes[1].axis('off')
    axes[2].imshow(img_both); axes[2].set_title("Сравнение (наложение)"); axes[2].axis('off')

    plt.suptitle(f"Валидация качества разметки: {img_name}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_IMG, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"✅ Визуализация сохранена: {OUTPUT_IMG}")

if __name__ == "__main__":
    main()