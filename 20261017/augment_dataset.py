# augment_dataset.py

import cv2
import numpy as np
from pathlib import Path

def flip_polygon_labels(lines):
    """좌우 반전 시 폴리곤 x좌표를 (1.0 - x)로 변환"""
    flipped_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:  # class_id + 최소 3개 점(x, y)
            continue
        
        cls_id = parts[0]
        coords = [float(p) for p in parts[1:]]
        
        flipped_coords = []
        for i in range(0, len(coords), 2):
            nx = max(0.0, min(1.0, 1.0 - coords[i]))      # x좌표 반전
            ny = coords[i + 1]                            # y좌표 유지
            flipped_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])
            
        flipped_lines.append(f"{cls_id} " + " ".join(flipped_coords))
    return flipped_lines

def augment_train_set():
    train_img_dir = Path("datasets/tactile_custom_yolo/train/images")
    train_lbl_dir = Path("datasets/tactile_custom_yolo/train/labels")

    if not train_img_dir.exists():
        print(f"[오류] 경로를 찾을 수 없습니다: {train_img_dir}")
        return

    # 기존 원본 이미지 목록 (기존에 증강된 파일은 제외)
    valid_exts = [".jpg", ".jpeg", ".png", ".heic", ".bmp"]
    image_files = [f for f in train_img_dir.iterdir() if f.suffix.lower() in valid_exts and "_aug_" not in f.name]
    
    print(f"원본 학습 이미지: {len(image_files)}장 발견. 증강 작업을 시작합니다...")

    created_count = 0

    for img_path in image_files:
        lbl_path = train_lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue

        # 원본 라벨 읽기
        with open(lbl_path, "r", encoding="utf-8") as f:
            original_labels = [line.strip() for line in f if line.strip()]

        # 한글/특수문자 경로 호환 이미지 로드
        img_array = np.fromfile(str(img_path), np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            continue

        base_name = img_path.stem
        ext = img_path.suffix

        # ========================================================
        # 증강 1: 좌우 반전 (Horizontal Flip) - 보행 환경 대칭성 확보
        # ========================================================
        aug_img_flip = cv2.flip(img, 1)
        aug_lbl_flip = flip_polygon_labels(original_labels)
        
        # ========================================================
        # 증강 2: 밝기 증가 (Sunny / Bright) - 직사광선 환경 모사
        # ========================================================
        aug_img_bright = np.clip(img.astype(np.float32) * 1.25 + 15, 0, 255).astype(np.uint8)
        
        # ========================================================
        # 증강 3: 밝기 감소 및 대비 완화 (Shadow / Cloudy) - 그늘 모사
        # ========================================================
        aug_img_dark = np.clip(img.astype(np.float32) * 0.75 - 10, 0, 255).astype(np.uint8)

        # ========================================================
        # 증강 4: 좌우 반전 + 대비 강조 (Flip + High Contrast)
        # ========================================================
        aug_img_flip_contrast = np.clip((aug_img_flip.astype(np.float32) - 128) * 1.2 + 128, 0, 255).astype(np.uint8)

        # 생성할 증강 조합 목록 정의
        augmentations = [
            ("_aug_flip", aug_img_flip, aug_lbl_flip),
            ("_aug_bright", aug_img_bright, original_labels),
            ("_aug_dark", aug_img_dark, original_labels),
            ("_aug_flip_contrast", aug_img_flip_contrast, aug_lbl_flip)
        ]

        # 증강 파일 저장
        for suffix, a_img, a_lbl in augmentations:
            new_img_name = f"{base_name}{suffix}{ext}"
            new_lbl_name = f"{base_name}{suffix}.txt"

            new_img_path = train_img_dir / new_img_name
            new_lbl_path = train_lbl_dir / new_lbl_name

            # 이미지 저장
            _, buf = cv2.imencode(ext, a_img)
            buf.tofile(str(new_img_path))

            # 라벨 텍스트 저장
            with open(new_lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(a_lbl))

            created_count += 1

    total_images = len(list(train_img_dir.glob("*.*")))
    print(f"\n[성공] 증강 완료!")
    print(f"- 새로 생성된 이미지/라벨: {created_count}장")
    print(f"- 최종 train 이미지 수: {total_images}장")

if __name__ == "__main__":
    augment_train_set()