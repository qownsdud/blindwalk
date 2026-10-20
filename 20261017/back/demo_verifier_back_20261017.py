# demo_verifier.py

import time
import cv2
import numpy as np
from ultralytics import YOLO

# 1. 학습된 최적 가중치 로드
model = YOLO(r"runs\segment\runs\tactile_train\yolo11n_seg_tactile\weights\best.pt")

# 블록 클래스 매핑
CLASS_MAP = {
    0: "점자블록",       # braille
    1: "선형블록(유도)", # go-block
    2: "점형블록(정지)", # stop-block
}

def fit_to_window(img, win_w, win_h):
    """창 크기에 맞춰 원본 비율을 완벽히 유지하고 남는 공간을 검은 여백으로 채움 (Letterbox)"""
    h, w = img.shape[:2]
    scale = min(win_w / w, win_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    pad_x = (win_w - new_w) // 2
    pad_y = (win_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas

# CLAHE (적응형 히스토그램 평활화) 객체
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def enhance_tactile_contrast(patch_bgr):
    """점자블록 패치의 명암비(그림자 및 돌기)를 적응형으로 극대화"""
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_enhanced = clahe.apply(l)
    enhanced_lab = cv2.merge((l_enhanced, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

def get_ground_homography(img_w, img_h):
    """화면 하단 사다리꼴 바닥을 실제 물리 평면(cm 단위)으로 펴주는 3x3 호모그래피 행렬"""
    src_pts = np.float32([
        [img_w * 0.35, img_h * 0.50],  # 좌상단 (원거리 바닥)
        [img_w * 0.65, img_h * 0.50],  # 우상단 (원거리 바닥)
        [img_w * 0.95, img_h * 0.98],  # 우하단 (발밑 근거리)
        [img_w * 0.05, img_h * 0.98],  # 좌하단 (발밑 근거리)
    ])
    dst_pts = np.float32([
        [0, 0],
        [180, 0],      # 폭 180cm (블록 6장 너비)
        [180, 350],    # 전방 350cm (블록 약 11.5장 길이)
        [0, 350],
    ])
    return cv2.getPerspectiveTransform(src_pts, dst_pts)

def measure_real_world_geometry(poly_pts, H):
    """2D 픽셀 좌표에 3x3 행렬 H를 곱해 실제 바닥 평면(cm)에서의 크기와 전방/좌우 비율 산출"""
    pts_2d = np.asarray(poly_pts, dtype=np.float32).reshape(-1, 1, 2)
    world_pts = cv2.perspectiveTransform(pts_2d, H).reshape(-1, 2)

    rect = cv2.minAreaRect(world_pts)
    (_, _), (real_w, real_h), _ = rect

    real_long = max(real_w, real_h)
    real_short = max(1.0, min(real_w, real_h))
    true_aspect = real_long / real_short

    # 실제 바닥 평면에서 좌우 폭(dx) 대비 전방 길이(dy) 계산
    dx = max(1.0, np.ptp(world_pts[:, 0]))  # 가로 퍼짐 (cm)
    dy = max(1.0, np.ptp(world_pts[:, 1]))  # 전방 뻗음 (cm)
    forward_ratio = dy / dx                 # 클수록 보행 진행 방향으로 뻗은 선형 유도선

    return real_long, real_short, true_aspect, forward_ratio

def split_into_linear_segments(pts):
    """꺾인 구간만 분할하되, convexHull로 빈 바닥을 채우지 않고 원본 형태 유지"""
    pts = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
    if len(pts) < 6:
        return [pts]

    rect = cv2.minAreaRect(pts.astype(np.float32))
    (cx, cy), (dim_w, dim_h), angle = rect
    rect_area = max(1.0, dim_w * dim_h)
    cnt_area = cv2.contourArea(pts)
    fill_ratio = cnt_area / rect_area

    # 회전 사각형의 긴 변/짧은 변 비율 계산
    long_side = max(dim_w, dim_h)
    short_side = max(1.0, min(dim_w, dim_h))

    # 충실도가 높거나 이미 충분히 얇고 긴 직선(비율 2.5 이상)이면 쪼개지 않고 그대로 반환
    if fill_ratio >= 0.55 or (long_side / short_side) >= 2.5 or long_side < 80:
        return [pts]

    # 심하게 꺾인 엘보우 구간만 바운딩 박스 중심 기준으로 상/하(또는 좌/우) 마스크 마스킹 분할
    x, y, w_box, h_box = cv2.boundingRect(pts)
    mask = np.zeros((y + h_box + 2, x + w_box + 2), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    segments = []
    # 더 긴 쪽 축의 절반을 기준으로 칼로 자르듯 깔끔하게 2등분 (삼각형 왜곡 방지)
    if w_box > h_box:
        mid_x = x + w_box // 2
        masks_split = [(mask[:, :mid_x], 0, 0), (mask[:, mid_x:], mid_x, 0)]
    else:
        mid_y = y + h_box // 2
        masks_split = [(mask[:mid_y, :], 0, 0), (mask[mid_y:, :], 0, mid_y)]

    for sub_m, ox, oy in masks_split:
        cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 200:
                c_shifted = c.reshape(-1, 2) + np.array([ox, oy])
                segments.append(c_shifted)

    return segments if len(segments) >= 2 else [pts]

def analyze_frame_simultaneously(result, img_shape, orig_frame):
    """각도(대각선)에 무관하게 순수 두께/길이 비율과 코너 각도로 정확히 선형/점형 판별"""
    h, w = img_shape[:2]
    valid_blocks = []

    if result.boxes is None:
        return valid_blocks

    boxes = result.boxes.xyxy.cpu().numpy().astype(int)
    clss = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    masks_xy = result.masks.xy if result.masks is not None else [None] * len(boxes)

    for i, cls_id in enumerate(clss):
        cname = CLASS_MAP.get(cls_id, f"CLASS_{cls_id}")
        x1, y1, x2, y2 = boxes[i]
        conf = confs[i]
        poly = masks_xy[i] if i < len(masks_xy) else None

        # [필터 1: 카메라 상단 50% 영역 무시]
        center_y = (y1 + y2) / 2
        if "블록" in cname and center_y < (h * 0.50):
            continue

        # [필터 2: 면적 기준 필터]
        box_area = (x2 - x1) * (y2 - y1)
        if "블록" in cname and box_area < (w * h * 0.012):
            continue

        if poly is not None and len(poly) >= 6:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
            
            # 1. 마스크 실제 면적(cnt_area)과 외곽 둘레(perimeter)를 이용한 '세장비(가늘고 긴 정도)' 계산
            # ★ 핵심: 블록이 30도 꺾여 있어도 실제 칠해진 면적과 둘레로 두께를 구하면 항상 얇게 나옵니다!
            cnt_area = max(1.0, cv2.contourArea(pts))
            perimeter = max(1.0, cv2.arcLength(pts, True))
            
            # 띠 형태에서 평균 두께(est_width)와 총 연장 길이(est_length) 역산
            # 둘레 ≈ 2 * 길이, 면적 ≈ 길이 * 두께
            est_length = perimeter / 2.0
            est_width = cnt_area / est_length
            true_slenderness = est_length / max(1.0, est_width)  # 꺾임 무관 진짜 길이/두께 비율!

            # 2. 회전 사각형 종횡비 보조 계산
            rect = cv2.minAreaRect(pts.astype(np.float32))
            (_, _), (sw, sh), _ = rect
            rect_aspect = max(sw, sh) / max(1.0, min(sw, sh))

            # [절대 판별 기준]
            # 대각선이든 꺾였든, 두께 대비 길이가 2.2배 이상 가늘고 긴 띠 형태라면 무조건 선형블록(GO)!
            if true_slenderness >= 2.2 or rect_aspect >= 2.2:
                seg_cname = "선형블록(유도)"
            elif true_slenderness < 1.6 and rect_aspect < 1.6:
                seg_cname = "점형블록(정지)"
            else:
                # 애매한 구간(1.6 ~ 2.2)만 YOLO 원래 예측 존중
                seg_cname = "점형블록(정지)" if "점형" in cname else "선형블록(유도)"

            valid_blocks.append((seg_cname, (x1, y1, x2, y2), conf, pts))
        else:
            valid_blocks.append((cname, (x1, y1, x2, y2), conf, poly))

    return valid_blocks

def run_video_demo(video_path: str, frame_stride: int = 5):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"오류: {video_path} 영상을 열 수 없습니다. 파일명을 확인해주세요.")
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0 or np.isnan(video_fps):
        video_fps = 30.0
    target_frame_time_ms = 1000.0 / video_fps

    window_name = "PoC Real-Time Demo Verifier"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if width > 0 and height > 0:
        cv2.resizeWindow(window_name, 960, int(960 * (height / width)))
    else:
        cv2.resizeWindow(window_name, 960, 540)

    frame_idx = 0
    last_hud_info = {}

    while cap.isOpened():
        loop_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        # 30fps 영상에서 5프레임마다 1회 추론 (Stride = 5)
        if frame_idx % frame_stride == 0:
            t0 = time.perf_counter()

            results = model.predict(
                frame, 
                imgsz=640, 
                conf=0.20,             # 최하위 노이즈 컷
                iou=0.45,              # 겹침 판단 기준
                agnostic_nms=True,     # 클래스 무관 중복 박스 제거
                verbose=False, 
                device='cuda'
            )

            valid_blocks = analyze_frame_simultaneously(results[0], frame.shape, frame)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            annotated_frame = frame.copy()
            overlay = frame.copy()
            
            # 1. 반투명 세그멘테이션 마스크 렌더링 (1:1 매핑)
            for cname, (x1, y1, x2, y2), conf, poly in valid_blocks:
                if poly is not None and len(poly) > 0:
                    pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
                    mask_color = (0, 0, 255) if "점형" in cname else (0, 255, 0)
                    cv2.fillPoly(overlay, [pts], mask_color)

            # 35% 투명도로 블록 영역 블렌딩
            cv2.addWeighted(overlay, 0.35, annotated_frame, 0.65, 0, annotated_frame)

            # 2. 바운딩 박스 및 텍스트 HUD 렌더링
            for cname, (x1, y1, x2, y2), conf, poly in valid_blocks:
                if "점형" in cname or "stop" in cname:
                    box_color = (0, 0, 255)    # 붉은색 (STOP 점형)
                    tag_name = "STOP (점형)"
                    font_color = (255, 255, 255)
                elif "선형" in cname or "go" in cname:
                    box_color = (0, 255, 0)    # 녹색 (GO 선형)
                    tag_name = "GO (선형)"
                    font_color = (0, 0, 0)
                else:
                    box_color = (0, 255, 255)  # 노란색 (포괄 점자블록 braille)
                    tag_name = "BRAILLE (일반)"
                    font_color = (0, 0, 0)

                # 굵기 3 바운딩 박스
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 3)

                # 라벨 텍스트
                label_txt = f"{tag_name} {conf:.2f}"
                (txt_w, txt_h), baseline = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                cv2.rectangle(annotated_frame, (x1, y1 - txt_h - 10), (x1 + txt_w + 10, y1), box_color, -1)
                cv2.putText(annotated_frame, label_txt, (x1 + 5, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, font_color, 2, cv2.LINE_AA)

            last_hud_info = {
                "infer_ms": elapsed_ms,
                "blocks": [b[0] for b in valid_blocks],
                "annotated": annotated_frame
            }

        # 시각화 출력 (스트라이드 유지)
        vis_frame = last_hud_info.get("annotated", frame).copy()
        ms = last_hud_info.get("infer_ms", 0.0)
        status_text = f"Stride:{frame_stride} | Infer+Post: {ms:.1f}ms (Budget: 166.7ms) | PASS: {ms < 166.7}"
        cv2.putText(vis_frame, status_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        rect = cv2.getWindowImageRect(window_name)
        win_w = rect[2] if rect[2] > 0 else 960
        win_h = rect[3] if rect[3] > 0 else 540
        canvas_frame = fit_to_window(vis_frame, win_w, win_h)

        cv2.imshow(window_name, canvas_frame)

        loop_elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
        wait_ms = max(1, int(target_frame_time_ms - loop_elapsed_ms))
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_video_demo("test_video/test_walking_30fps_1.mp4", frame_stride=5)