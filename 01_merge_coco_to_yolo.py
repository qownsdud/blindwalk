# 01_merge_coco_to_yolo.py

import json
import yaml
from pathlib import Path
from PIL import Image, ImageOps

def process_single_coco_split(split_dir: Path, out_img_dir: Path, out_lbl_dir: Path, prefix: str):
    """단일 COCO split(train 또는 valid)의 이미지를 보정하고 YOLO txt 라벨로 저장"""
    json_files = list(split_dir.glob("*.json"))
    if not json_files:
        return 0

    with open(json_files[0], "r", encoding="utf-8") as f:
        data = json.load(f)

    images_info = {img["id"]: img for img in data.get("images", [])}
    label_dict = {img_id: [] for img_id in images_info.keys()}

    # 모든 세그멘테이션 어노테이션을 단일 클래스 0번으로 처리
    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id not in images_info:
            continue

        json_w = images_info[img_id]["width"]
        json_h = images_info[img_id]["height"]
        segmentation = ann.get("segmentation", [])

        if not segmentation or not isinstance(segmentation, list):
            continue

        for poly in segmentation:
            if len(poly) < 6:
                continue
            norm_poly = []
            for i in range(0, len(poly), 2):
                nx = max(0.0, min(1.0, poly[i] / json_w))
                ny = max(0.0, min(1.0, poly[i + 1] / json_h))
                norm_poly.extend([f"{nx:.6f}", f"{ny:.6f}"])

            # 단일 클래스 ID: 0 (tactile_block)
            line = "0 " + " ".join(norm_poly)
            label_dict[img_id].append(line)

    converted_count = 0
    for img_id, img_info in images_info.items():
        raw_fname = img_info["file_name"]
        src_img_path = split_dir / raw_fname
        if not src_img_path.exists():
            continue

        # 데이터셋 간 파일명 충돌을 방지하기 위해 접두사(prefix) 부여
        unique_name = f"{prefix}_{raw_fname}"
        dst_img_path = out_img_dir / unique_name

        # 1. EXIF 회전 정보를 반영하여 실제 픽셀 좌표계 일치화
        with Image.open(src_img_path) as im:
            im_trans = ImageOps.exif_transpose(im)
            im_trans.load()
            im_trans.save(dst_img_path)

        # 2. YOLO 라벨 텍스트 저장
        txt_name = Path(unique_name).stem + ".txt"
        dst_lbl_path = out_lbl_dir / txt_name
        with open(dst_lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(label_dict[img_id]))

        converted_count += 1

    return converted_count

def merge_and_convert_datasets():
    # 원본 데이터셋 폴더 목록
    input_datasets = [
        Path("datasets/raw_dataset_1"),
        Path("datasets/raw_dataset_2")
    ]
    
    # 통합 출력 경로
    unified_dir = Path("datasets/tactile_unified_yolo")
    
    for split in ["train", "valid"]:
        img_out = unified_dir / split / "images"
        lbl_out = unified_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        total_split_count = 0
        for idx, ds_dir in enumerate(input_datasets, start=1):
            target_sp = ds_dir / split
            # val / valid 둘 다 대응
            if not target_sp.exists() and split == "valid":
                target_sp = ds_dir / "val"

            if target_sp.exists():
                count = process_single_coco_split(
                    split_dir=target_sp,
                    out_img_dir=img_out,
                    out_lbl_dir=lbl_out,
                    prefix=f"ds{idx}"
                )
                print(f"[{split}] {ds_dir.name} 변환 완료: {count}장")
                total_split_count += count

        print(f"==> [{split}] 총 합계: {total_split_count}장 통합 완료\n")

    # data.yaml 생성
    data_yaml = {
        "path": str(unified_dir.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "nc": 1,
        "names": {
            0: "tactile_block"
        }
    }

    with open(unified_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.dump(data_yaml, f, allow_unicode=True, sort_keys=False)

    print(f"[성공] 통합 data.yaml 생성 완료: {unified_dir / 'data.yaml'}")

if __name__ == "__main__":
    merge_and_convert_datasets()