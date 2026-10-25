# train_obstacle_18cls_full.py
"""
BlindWalk 18개 클래스 인스턴스 세그멘테이션 풀 파인튜닝(Full Fine-tuning) 스크립트
- 과적합 예방 자동 조기 종료(Early Stopping, patience=15) 탑재
- 전체 레이어 가중치 학습 (freeze 없음)
- 검증된 최고 성능 하이퍼파라미터(Mosaic, Copy-Paste, Cosine LR 등) 적용
"""
import os
import glob
from pathlib import Path
from ultralytics import YOLO

def main():
    MODEL_WEIGHTS = "yolo11n-seg.pt"
    DATA_YAML = "data_obstacle_18cls_seg.yaml"
    PROJECT = "runs/segment"
    NAME = "yolo11n-seg-18c-final_master150"

    print("=" * 70)
    print("🚀 [BlindWalk 18개 클래스 풀 파인튜닝 시작]")
    print(f" - 사전학습 모델: {MODEL_WEIGHTS}")
    print(f" - 데이터셋 설정: {DATA_YAML}")
    print(f" - 출력 디렉터리: {PROJECT}/{NAME}")
    print("=" * 70)

    # 1. 이전 라벨 캐시(.cache) 완전 삭제 (클래스 매핑 충돌 방지)
    label_dirs = [
        os.path.join("datasets", "20261024_18cls", "final_unified_seg", "labels", "train"),
        os.path.join("datasets", "20261024_18cls", "final_unified_seg", "labels", "val")
    ]
    for l_dir in label_dirs:
        if os.path.exists(l_dir):
            for cache_file in glob.glob(os.path.join(l_dir, "*.cache")):
                try:
                    os.remove(cache_file)
                    print(f"🧹 기존 캐시 파일 삭제: {cache_file}")
                except Exception as e:
                    print(f"⚠️ 캐시 삭제 경고: {e}")

    # 2. 모델 로드
    print(f"\n📦 모델 로드 중: {MODEL_WEIGHTS} ...")
    model = YOLO(MODEL_WEIGHTS)

    # 3. 18개 클래스 풀 파인튜닝 실행 (과적합 방지 patience=15 적용)
    print("\n🔥 풀 파인튜닝(Full Fine-tuning) 학습을 시작합니다...")
    results = model.train(
        data=DATA_YAML,
        epochs=150,             # 최대 에포크 수
        patience=15,            # ⭐ 과적합 방지 조기 종료 (15에포크 동안 개선 없으면 자동 중단)
        batch=16,               # RTX 5060 Ti (8.5GB VRAM) 최적 배치 크기
        imgsz=640,
        device=0,               # NVIDIA GeForce RTX 5060 Ti
        workers=4,
        amp=True,               # Mixed Precision으로 속도 극대화 및 VRAM 절약
        seed=42,
        
        # 1번 전략: 백본 고정 없이 전체 레이어 풀 파인튜닝
        freeze=None,

        # 스케줄러 및 손실 가중치
        cos_lr=True,            # 코사인 어닐링 학습률 스케줄러
        box=7.5,
        cls=1.2,
        dfl=1.5,

        # 데이터 증강 (Augmentation)
        mosaic=1.0,             # 모자이크 증강 적극 활용
        close_mosaic=10,        # 마지막 10 에포크는 왜곡 없는 실제 이미지로 정밀 수렴
        copy_paste=0.50,        # 핵심 인스턴스 배경 합성 증강
        erasing=0.40,           # 부분 가림(Occlusion) 대응 랜덤 지우기
        perspective=0.0008,     # 3D 노면 원근 왜곡 대응
        degrees=8.0,            # 카메라 흔들림 회전
        translate=0.10,         # 상하좌우 이동
        scale=0.50,             # 크기 스케일링 (0.5x ~ 1.5x)
        hsv_h=0.015,
        hsv_s=0.70,
        hsv_v=0.50,
        fliplr=0.5,             # 좌우 반전
        flipud=0.0,             # 상하 반전 금지 (하늘-바닥 역전 방지)

        # 결과 저장 설정
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        save=True,              # 최고 성능 모델 best.pt 자동 저장
        save_period=10,         # 10 에포크마다 체크포인트 저장
        plots=True              # 혼동행렬, PR곡선, 학습 곡선 자동 시각화 생성
    )

    print("\n" + "=" * 70)
    print(f"🎉 [학습 완료] 최적 가중치는 {PROJECT}/{NAME}/weights/best.pt 에 저장되었습니다.")
    print("=" * 70)

if __name__ == "__main__":
    main()
