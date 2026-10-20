# 02_check_labels.py

import cv2
import numpy as np
from pathlib import Path

def inspect_preview(dataset_dir: Path, samples: int = 4):
    img_dir = dataset_dir / "train/images"
    lbl_dir = dataset_dir / "train/labels"
    out_dir = Path("datasets/preview_inspect")
    out_dir.mkdir(parents=True, exist_ok=True)

    img_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if not img_files:
        print("[경고] 검사할 이미지를 찾지 못했습니다.")
        return

    print(f"총 {min(samples, len(img_files))}장의 샘플 라벨 검사를 시작합니다...")

    for img_path in img_files[:samples]:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    coords = np.array([float(p) for p in parts[1:]]).reshape(-1, 2)
                    pts = np.int32(coords * [w, h]).reshape(-1, 1, 2)
                    # 초록색 외곽선 표시
                    cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

        out_path = out_dir / f"check_{img_path.name}"
        cv2.imwrite(str(out_path), img)
        print(f"미리보기 생성 완료: {out_path}")

if __name__ == "__main__":
    inspect_preview(Path("datasets/tactile_unified_yolo"), samples=4)