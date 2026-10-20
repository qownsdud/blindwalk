# convert_coco_to_yolo.py

import json
import os
import shutil
import yaml
from pathlib import Path
from PIL import Image, ImageOps

def convert_coco_split(split_dir: Path, output_dir: Path, class_mapping: dict):
    # _annotations.coco.json 파일 탐색
    json_path = list(split_dir.glob("*.json"))
    if not json_path:
        print(f"[건너뜀] {split_dir} 에 JSON 파일이 없습니다.")
        return None

    with open(json_path[0], "r", encoding="utf-8") as f:
        data = json.load(f)

    cat_id_to_name = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    images_info = {img["id"]: img for img in data.get("images", [])}

    img_out_dir = output_dir / "images"
    lbl_out_dir = output_dir / "labels"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    label_dict = {img_id: [] for img_id in images_info.keys()}

    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        if img_id not in images_info or cat_id not in cat_id_to_name:
            continue

        raw_name = cat_id_to_name[cat_id]
        
        # 지정된 클래스 매핑에 없으면 건너뜀
        if raw_name not in class_mapping:
            continue
        cls_idx = class_mapping[raw_name]

        # COCO JSON 기준 원본 가로/세로 규격
        json_w = images_info[img_id]["width"]
        json_h = images_info[img_id]["height"]

        segmentation = ann.get("segmentation", [])
        if not segmentation or not isinstance(segmentation, list):
            continue

        # 단일/다중 폴리곤 정규화 (0.0 ~ 1.0)
        for poly in segmentation:
            if len(poly) < 6:
                continue
            norm_poly = []
            for i in range(0, len(poly), 2):
                nx = max(0.0, min(1.0, poly[i] / json_w))
                ny = max(0.0, min(1.0, poly[i + 1] / json_h))
                norm_poly.extend([f"{nx:.6f}", f"{ny:.6f}"])

            line = f"{cls_idx} " + " ".join(norm_poly)
            label_dict[img_id].append(line)

    # 이미지 처리 (EXIF 방향 자동 보정 후 저장) 및 txt 라벨 파일 생성
    valid_image_count = 0
    for img_id, img_info in images_info.items():
        file_name = img_info["file_name"]
        src_img = split_dir / file_name

        if not src_img.exists():
            continue

        dst_img = img_out_dir / file_name
        
        # 1. EXIF 회전 정보를 반영하여 실제 이미지 픽셀 회전 보정 저장
        with Image.open(src_img) as im:
            im_trans = ImageOps.exif_transpose(im)
            im_trans.save(dst_img)

        # 2. YOLO 포맷 txt 라벨 저장
        txt_name = Path(file_name).stem + ".txt"
        dst_lbl = lbl_out_dir / txt_name
        with open(dst_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(label_dict[img_id]))

        valid_image_count += 1

    print(f"  - 완료: {split_dir.name} ({valid_image_count}장 이미지 변환)")
    return True

def run_conversion():
    # 현재 디렉토리 구조 기준 경로 설정
    dataset_root = Path("datasets/tactile-custom-v2.v1i.coco-segmentation")
    yolo_root = Path("datasets/tactile_custom_yolo")

    # =========================================================================
    # [핵심] 클래스 교정 매핑:
    # Roboflow에서 '선형블록'을 'stop-block'으로 라벨링했으므로,
    # 'stop-block' 라벨을 기존 모델의 선형블록 인덱스인 0(go-block)으로 지정합니다.
    # 만약 Roboflow에서 'go-block'으로 라벨링했던 것이 점형블록이었다면 1로 바뀝니다.
    # =========================================================================
    class_mapping = {
        "stop-block": 0,  # 잘못 라벨링된 stop-block -> 실제 선형블록(go-block, ID: 0)으로 변환
        "go-block": 1     # 잘못 라벨링된 go-block -> 실제 점형블록(stop-block, ID: 1)으로 변환
    }

    # 만약 '선형'만 stop-block으로 찍고 점형은 아예 안 찍으셨다면:
    # 위 설정 그대로 두시면 모든 stop-block 라벨이 정상적으로 0(go-block)으로 변경됩니다.

    splits = ["train", "valid", "test"]
    for sp in splits:
        sp_dir = dataset_root / sp
        if sp_dir.exists():
            print(f"변환 시작: {sp} ...")
            convert_coco_split(sp_dir, yolo_root / sp, class_mapping)

    # 3. data.yaml 자동 생성 (절대 경로 슬래시 정규화)
    data_yaml = {
        "path": str(yolo_root.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": {
            0: "go-block",
            1: "stop-block"
        }
    }

    with open(yolo_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    print("\n[성공] 데이터셋 변환 완료!")
    print(f"- 생성된 data.yaml 위치: {yolo_root / 'data.yaml'}")

if __name__ == "__main__":
    run_conversion()