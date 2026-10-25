# upload_results_to_wandb.py
"""
가장 최근에 완주된 YOLO11n-seg 18클래스 학습 결과를
W&B 팀 프로젝트(zion031721-nope/blind-walk-perception)에 소급 업로드하는 스크립트
"""
import os
import sys
import io
import csv
import glob
import yaml
from pathlib import Path
import wandb

# Windows 콘솔 인코딩 방어
if sys.platform.startswith("win"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def main():
    ENTITY = "jjn010125-"
    PROJECT = "blind-walk-perception-18cls-14000imgs"
    RUN_DIR = Path("runs/segment/runs/segment/yolo11n-seg-18c-final_master150")
    RUN_NAME = "yolo11n-seg-18c-final_master150"

    print("=" * 70)
    print(f"[W&B Upload Start] {ENTITY}/{PROJECT}")
    print(f" - Source Directory: {RUN_DIR}")
    print("=" * 70)

    if not RUN_DIR.exists():
        raise FileNotFoundError(f"학습 결과 디렉터리를 찾을 수 없습니다: {RUN_DIR}")

    # 1. Config 로드 (args.yaml)
    args_file = RUN_DIR / "args.yaml"
    config_dict = {}
    if args_file.exists():
        with open(args_file, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f) or {}

    config_dict.update({
        "uploaded_source": str(RUN_DIR),
        "classes_count": 18,
        "model_architecture": "yolo11n-seg",
        "dataset": "final_unified_seg (14,260 images)"
    })

    # 2. W&B Run 초기화
    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=RUN_NAME,
        tags=["yolo11n-seg", "18-class", "final-master", "150epochs", "early-stopping"],
        notes="최종 완성된 18개 클래스(점자블록, 차량, 사람, 횡단보도, 승강기 등 14,260장) 150 에포크 풀 파인튜닝 학습 결과",
        config=config_dict,
        reinit="finish_previous"
    )

    print(f"[OK] W&B Run Created: {run.name} (ID: {run.id})")
    print(f"Run URL: {run.url}")

    # 3. results.csv 파싱 및 에포크별 메트릭 로깅
    csv_file = RUN_DIR / "results.csv"
    if csv_file.exists():
        print(f"\n[Logging Epoch Metrics] {csv_file} ...")
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = [h.strip() for h in next(reader)]
            epoch_count = 0
            for row in reader:
                if not row:
                    continue
                row_dict = {}
                for h, val in zip(headers, row):
                    val = val.strip()
                    try:
                        row_dict[h] = float(val) if "." in val or "e" in val.lower() else int(val)
                    except ValueError:
                        row_dict[h] = val

                epoch_val = int(row_dict.get("epoch", epoch_count + 1))
                wandb.log(row_dict, step=epoch_val)
                epoch_count += 1

        print(f" -> Total {epoch_count} epochs metrics logged!")

    # 4. 시각화 이미지 업로드
    print("\n[Logging Evaluation Plots and Batches] ...")
    image_patterns = [
        "*.png",
        "val_batch*.jpg",
        "train_batch0.jpg",
        "train_batch1.jpg",
        "labels.jpg"
    ]
    logged_images = {}
    for pat in image_patterns:
        for img_path in RUN_DIR.glob(pat):
            key_name = f"eval_plots/{img_path.stem}"
            logged_images[key_name] = wandb.Image(str(img_path), caption=img_path.name)

    if logged_images:
        wandb.log(logged_images)
        print(f" -> Total {len(logged_images)} evaluation images logged!")

    # 5. 핵심 가중치(best.pt) Artifact 등록
    best_pt = RUN_DIR / "weights" / "best.pt"
    if best_pt.exists():
        print(f"\n[Logging Model Artifact] {best_pt} (size: {best_pt.stat().st_size / 1e6:.2f} MB) ...")
        artifact = wandb.Artifact(
            name="yolo11n-seg-18c-best-model",
            type="model",
            description="18-Class YOLO11n Segmentation Best Model (Bbox mAP50 77.0%, Mask mAP50 72.9%)",
            metadata={
                "epochs": 150,
                "bbox_map50": 0.7688,
                "mask_map50": 0.7290,
                "classes": 18
            }
        )
        artifact.add_file(str(best_pt), name="best.pt")
        run.log_artifact(artifact)
        print(" -> Model Artifact upload complete!")

    # 6. Run 마무리
    run_url = getattr(run, "url", "N/A")
    run.finish()

    print("\n" + "=" * 70)
    print("[SUCCESS] All training metrics and models uploaded to W&B!")
    print(f"URL: {run_url}")
    print("=" * 70)

if __name__ == "__main__":
    main()
