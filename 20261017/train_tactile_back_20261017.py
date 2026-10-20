# train_tactile.py

from ultralytics import YOLO

def main():
    # 1. 사전학습된 YOLO11 인스턴스 세그멘테이션 모델 로드
    # 처음부터 학습한다면 "yolo11n-seg.pt" 사용
    model = YOLO("yolo11n-seg.pt")

    # 2. 데이터 증강 하이퍼파라미터가 포함된 학습 실행 (blur 제거 완료)
    results = model.train(
        data=r"datasets\\tactile_yolo\data.yaml",  # 본인의 dataset.yaml 경로로 수정해주세요!
        epochs=100,                      # 에포크 100 설정
        patience=20,                     # 20 에포크 동안 개선 없으면 자동 중단
        imgsz=640,
        batch=16,                        # 본인 GPU VRAM 용량에 맞게 조절 (8, 16, 32 등)
        device='cuda',
        workers=4,
        box=7.5,
        cls=0.5,
        
        # ==========================================
        # [핵심 데이터셋 증강(Augmentation) 설정]
        # ==========================================
        
        # ① 원근 변환 및 회전
        degrees=20.0,       # 이미지 회전 각도 범위 (±20도)
        perspective=0.0005, # 원근 변환 강도 (입체감 부여)
        shear=2.0,          # 전단(밀림) 변환
        translate=0.1,      # 이미지 평행 이동 비율
        scale=0.5,          # 스케일(줌인/줌아웃) 증강 범위
        
        # ② 밝기 및 명암비/채도 조절 (HSV)
        hsv_h=0.015,        # 색조(Hue) 변화
        hsv_s=0.7,          # 채도(Saturation) 변화
        hsv_v=0.4,          # 명암/밝기(Value) 변화
        
        # ③ 모자이크 및 믹스업
        mosaic=1.0,         # 4장의 이미지를 모자이크 형태로 병합 (확률 100%)
        mixup=0.15,         # 두 이미지를 반투명하게 겹치는 믹스업 확률
        
        # 기타 설정
        save=True,
        project="runs/segment",
        name="tactile_augmented_train"
    )

    print("강화된 데이터 증강 학습이 완료되었습니다!")

if __name__ == '__main__':
    main()