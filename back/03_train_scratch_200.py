# 03_train_scratch.py

from ultralytics import YOLO

def main():
    # 공식 백본 가중치 로드
    model = YOLO("yolo11n-seg.pt")

    results = model.train(
        data="datasets/tactile_unified_yolo/data.yaml",
        epochs=100,
        patience=20,            # 20 에포크 동안 검증 지표 진전이 없으면 자동 조기 종료
        imgsz=200,
        batch=16,
        device="cuda",
        workers=4,
        
        # 보행자 카메라 흔들림 및 야외 조도 대응 증강
        degrees=15.0,
        perspective=0.0005,
        shear=2.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=0.5,
        mixup=0.10,

        save=True,
        project="runs/segment",
        name="tactile_unified_v1"
    )
    print("\n학습이 성공적으로 완료되었습니다!")

if __name__ == "__main__":
    main()