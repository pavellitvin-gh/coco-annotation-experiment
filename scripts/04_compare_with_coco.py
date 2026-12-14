import json
import numpy as np
from pathlib import Path

# ================= НАСТРОЙКИ =================
ANNOTATION_DIR = Path(r'C:\razm\LOCAL\coco\coco_cars_sample_') # Папка с вашими JSON
GT_JSON = Path(r'C:\razm\LOCAL\coco\coco_ground_truth.json')
# =============================================

def iou_bbox(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2]-box1[0])*(box1[3]-box1[1])
    a2 = (box2[2]-box2[0])*(box2[3]-box2[1])
    union = a1 + a2 - inter
    return inter/union if union > 0 else 0

def main():
    with open(GT_JSON, 'r', encoding='utf-8') as f:
        gt_data = json.load(f)

    results = []
    for json_file in ANNOTATION_DIR.glob('*.json'):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        my_boxes = []
        for shape in data['shapes']:
            if shape['label'] in ['car', 'bus', 'truck']: # Учитываем транспорт
                pts = shape['points']
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                my_boxes.append([min(xs), min(ys), max(xs), max(ys)])
        
        gt_boxes = []
        for ann in gt_data.get(json_file.stem, []):
            if 'bbox' in ann:
                x, y, w, h = ann['bbox']
                gt_boxes.append([x, y, x+w, y+h])
        
        ious = []
        for gt_box in gt_boxes:
            if my_boxes:
                ious.append(max(iou_bbox(gt_box, mb) for mb in my_boxes))
            else:
                ious.append(0.0)
        
        results.append({
            'image': json_file.stem, 'n_gt': len(gt_boxes), 'n_my': len(my_boxes),
            'mean_iou': np.mean(ious) if ious else 0,
            'missed': sum(1 for i in ious if i == 0),
            'fp': max(0, len(my_boxes) - len(gt_boxes))
        })

    avg_iou = np.mean([r['mean_iou'] for r in results])
    total_missed = sum(r['missed'] for r in results)
    total_fp = sum(r['fp'] for r in results)

    print("=" * 70)
    print("📊 СРАВНЕНИЕ РАЗМЕТКИ С COCO GT")
    print("=" * 70)
    print(f"Изображений: {len(results)}")
    print(f"Средний IoU: {avg_iou:.3f}")
    print(f"Объектов в COCO: {sum(r['n_gt'] for r in results)}")
    print(f"Нашли вы: {sum(r['n_my'] for r in results)}")
    print(f"Пропущено: {total_missed}")
    print(f"Лишних (FP): {total_fp}")
    print("=" * 70)

if __name__ == "__main__":
    main()