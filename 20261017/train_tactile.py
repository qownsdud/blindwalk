# train_tactile.py

from ultralytics import YOLO

def main():
    # 1. 트리 구조에 맞춘 이전 최고 성능 가중치 경로
    model = YOLO(r"runs/segment/runs/segment/tactile_augmented_train-2/weights/best.pt")

    # 2. 미세조정(Fine-tuning) 학습 실행
    results = model.train(
        # [데이터셋 경로: datasets 폴더 하위로 지정]
        data=r"datasets/tactile_custom_yolo/data.yaml",
        epochs=50,
        patience=15,
        imgsz=640,
        batch=16,
        device='cuda',
        workers=4,
        box=7.5,
        cls=0.5,

        # [망각 방지 파인튜닝 파라미터]
        lr0=0.001,
        freeze=10,

        # [데이터 증강 파라미터]
        degrees=20.0,
        perspective=0.0005,
        shear=2.0,
        translate=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=0.5,
        mixup=0.15,

        # [저장 경로 설정]
        save=True,
        project="runs/segment",
        name="tactile_finetuned_v3"
    )

    print("강화된 데이터 증강 기반 미세조정(파인튜닝) 학습이 완료되었습니다!")

if __name__ == '__main__':
    main()