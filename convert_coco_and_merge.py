# convert_coco_and_merge.py
"""
COCO Segmentation 데이터셋(Car, Human)을 BlindWalk 18-Class YOLO-Seg 포맷으로 변환하고
수량 조절(밸런싱)을 거쳐 기존 final_unified_seg 데이터셋에 안전하게 병합하는 스크립트.
"""
import os
import sys
import glob
import json
import random
import shutil
from pathlib import Path

# Windows 콘솔 utf-8 인코딩 보장
if sys.platform.startswith("win"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 설정: 클래스 균형을 맞추기 위한 샘플링 상한선
MAX_HUMAN_IMAGES = 1500  # 사람 데이터셋 (기존에 부족했던 person 대폭 보강)
MAX_CAR_IMAGES = 800     # 자동차 데이터셋 (차량 다양성 보강)

TARGET_DATASET = Path("datasets/20261024_18cls/final_unified_seg")
CAR_DIR = Path("datasets/car.v1i.coco-segmentation")
HUMAN_DIR = Path("datasets/Human.v1i.coco-segmentation")

# 18개 클래스 기준 타깃 ID
CLASS_VEHICLE = 10
CLASS_PERSON = 11

def parse_coco_dataset(dataset_root, allowed_cat_names, target_class_id):
    """COCO JSON 파일을 파싱하여 (이미지 절대경로, YOLO-seg 라벨 문자열 리스트) 목록 반환"""
    samples = []
    json_files = sorted(glob.glob(str(dataset_root / "**" / "_annotations.coco.json"), recursive=True))
    
    for jf in json_files:
        json_path = Path(jf)
        img_dir = json_path.parent
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 타깃 카테고리 ID 매핑
        target_cat_ids = set()
        for cat in data.get("categories", []):
            if str(cat.get("name", "")).strip().lower() in [x.lower() for x in allowed_cat_names]:
                target_cat_ids.add(cat["id"])

        # 이미지 메타데이터: {image_id: (file_name, width, height)}
        images_map = {}
        for img in data.get("images", []):
            images_map[img["id"]] = (img["file_name"], float(img["width"]), float(img["height"]))

        # 어노테이션 수집: {image_id: [yolo_line, ...]}
        img_annos = {}
        for anno in data.get("annotations", []):
            if anno.get("category_id") not in target_cat_ids:
                continue
            seg = anno.get("segmentation", [])
            if not seg:
                continue

            # polygon list: [[x1, y1, x2, y2, ...]]
            # 간혹 복수 polygon이거나 비정상 좌표 필터링
            polygons = seg if isinstance(seg[0], list) else [seg]
            img_id = anno["image_id"]
            if img_id not in images_map:
                continue

            file_name, w, h = images_map[img_id]
            if w <= 0 or h <= 0:
                continue

            for poly in polygons:
                if len(poly) < 6:  # 최소 3개 점
                    continue
                norm_coords = []
                for i in range(0, len(poly), 2):
                    x = max(0.0, min(1.0, poly[i] / w))
                    y = max(0.0, min(1.0, poly[i+1] / h))
                    norm_coords.append(f"{x:.6f} {y:.6f}")
                yolo_line = f"{target_class_id} " + " ".join(norm_coords)
                img_annos.setdefault(img_id, []).append(yolo_line)

        # 실제 이미지가 존재하는지 확인 후 샘플 추가
        for img_id, lines in img_annos.items():
            if not lines:
                continue
            file_name, _, _ = images_map[img_id]
            img_path = img_dir / file_name
            if img_path.exists():
                samples.append((img_path, lines))

    return samples

def main():
    random.seed(42)
    print("=" * 70)
    print("🔄 [COCO -> YOLO-Seg 18클래스 변환 및 데이터셋 병합]")
    print(f" - 대상 데이터셋: {TARGET_DATASET}")
    print(f" - 사람(Human) 목표 수량: 최대 {MAX_HUMAN_IMAGES}장")
    print(f" - 자동차(Car) 목표 수량: 최대 {MAX_CAR_IMAGES}장")
    print("=" * 70)

    # 1. Car 데이터 파싱 (부품 제외, 차량 전체 본체만 선택)
    print("\n[1/4] Car 데이터셋 파싱 중...")
    car_samples = parse_coco_dataset(CAR_DIR, allowed_cat_names=["car"], target_class_id=CLASS_VEHICLE)
    print(f" -> 파싱 완료된 Car 이미지: {len(car_samples)}장")

    # 2. Human 데이터 파싱 (사람 전체 선택)
    print("\n[2/4] Human 데이터셋 파싱 중...")
    human_samples = parse_coco_dataset(HUMAN_DIR, allowed_cat_names=["human", "person", "0"], target_class_id=CLASS_PERSON)
    print(f" -> 파싱 완료된 Human 이미지: {len(human_samples)}장")

    # 3. 수량 조절 (샘플링 셔플)
    random.shuffle(car_samples)
    random.shuffle(human_samples)
    sampled_car = car_samples[:MAX_CAR_IMAGES]
    sampled_human = human_samples[:MAX_HUMAN_IMAGES]
    print(f"\n[3/4] 수량 조절(밸런싱) 적용 결과:")
    print(f" -> 추가될 Car 이미지: {len(sampled_car)}장")
    print(f" -> 추가될 Human 이미지: {len(sampled_human)}장")

    # 4. final_unified_seg 에 8:2 (train:val) 분할 병합
    print("\n[4/4] 데이터셋 병합 수행 중 (Train: 80% / Val: 20%)...")
    all_new_items = []
    for img_path, lines in sampled_car:
        all_new_items.append(("rf_car", img_path, lines))
    for img_path, lines in sampled_human:
        all_new_items.append(("rf_human", img_path, lines))

    random.shuffle(all_new_items)
    val_cut = int(len(all_new_items) * 0.20)
    val_items = all_new_items[:val_cut]
    train_items = all_new_items[val_cut:]

    for split, items in [("train", train_items), ("val", val_items)]:
        img_out_dir = TARGET_DATASET / "images" / split
        lbl_out_dir = TARGET_DATASET / "labels" / split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for prefix, img_path, lines in items:
            stem = f"{prefix}_{img_path.stem}"
            dest_img = img_out_dir / f"{stem}{img_path.suffix}"
            dest_lbl = lbl_out_dir / f"{stem}.txt"

            shutil.copy2(img_path, dest_img)
            with open(dest_lbl, "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines) + "\n")

    # 5. 기존 라벨 캐시(.cache) 완전 삭제
    for cache_file in TARGET_DATASET.glob("labels/**/*.cache"):
        try:
            cache_file.unlink()
            print(f"🧹 캐시 삭제: {cache_file.name}")
        except Exception:
            pass

    print("\n" + "=" * 70)
    print(f"🎉 [병합 완료!]")
    print(f" - Train에 추가됨: {len(train_items)}장")
    print(f" - Val에 추가됨  : {len(val_items)}장")
    print(f" - 총 추가된 데이터: {len(all_new_items)}장 (Car {len(sampled_car)} + Human {len(sampled_human)})")
    print("=" * 70)

if __name__ == "__main__":
    main()
