# 04_verify_video_clean.py (초당 2회 탐지 & 1배속 최적화 버전)

import time
import cv2
import numpy as np
from ultralytics import YOLO

# =============================================================================
# [계수 튜닝 설정 구역 (TUNING CONFIG)]
# =============================================================================
CONFIG = {
    # 1. 모델 경로 및 추론 주기 설정
    "TACTILE_WEIGHT_PATH": r"runs/segment/runs/segment/tactile_unified_v1/weights/best.pt",
    "TACTILE_CONF": 0.25,
    "OBSTACLE_CONF": 0.40,
    "DETECT_PER_SEC": 2.0,        # [변경됨] 초당 탐지 횟수 (2.0 = 1초에 2번, 즉 0.5초마다 1회 탐지)
    "PLAYBACK_SPEED": 1.0,        # 재생 배속 (1.0 = 정속 1배속)

    # 2. 원거리 차단 영역 (ROI)
    "ROI_TOP_RATIO": 0.45,        # 화면 상단 차단 비율 (상단 45% 무시)

    # 3. 색상 게이트 (HSV)
    "HSV_H_MIN": 12,
    "HSV_H_MAX": 42,
    "HSV_S_MIN": 22,
    "HSV_V_MIN": 40,
    "YELLOW_AREA_RATIO": 0.06,

    # 4. 각도 및 기하학 판별 계수
    "MIN_CONTOUR_AREA": 400, # 400
    "TURN_ANGLE_THRESHOLD": 15.0,
    "BRANCH_WIDTH_RATIO": 1.55, # 1.55
    "DISCONNECT_AR_RATIO": 1.00, # 1.65

    # 5. 시공간 일관성 필터 계수 (메모리q 기억력 강화)
    "TEMPORAL_ALPHA": 1.00,        # 탐지된 영역을 반영하는 속도 (높을수록 즉각 반응)
    "TEMPORAL_DECAY": 1.00,        # [추가] 탐지되지 않았을 때 기억을 지우는 속도 (낮을수록 이전 위치를 오래 기억함)
    "TEMPORAL_THRESH": 0.35,       # 유효 마스크 인정 임계값
    "SPATIAL_GATE_MARGIN": 120,    # 허용 이동 반경
    "FILTER_DOWNSCALE": 0.15, # 0.25
}
# =============================================================================

tactile_model = YOLO(CONFIG["TACTILE_WEIGHT_PATH"])
obstacle_model = YOLO("yolo11n.pt")
OBSTACLE_CLASSES = [0, 1, 2, 3, 9, 11, 13]

def is_yellow_tactile_fast(frame, mask_pts):
    """폴리곤 Bounding Box 영역만 잘라내어 초고속 HSV 노란색 검사 수행"""
    h, w = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(mask_pts)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + bw), min(h, y + bh)
    if x2 <= x1 or y2 <= y1:
        return False

    roi_bgr = frame[y1:y2, x1:x2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted_pts = mask_pts - [x1, y1]
    cv2.fillPoly(local_mask, [shifted_pts.reshape(-1, 1, 2)], 255)

    total_pixels = cv2.countNonZero(local_mask)
    if total_pixels == 0:
        return False

    lower_yellow = np.array([CONFIG["HSV_H_MIN"], CONFIG["HSV_S_MIN"], CONFIG["HSV_V_MIN"]])
    upper_yellow = np.array([CONFIG["HSV_H_MAX"], 255, 255])
    yellow_mask = cv2.inRange(roi_hsv, lower_yellow, upper_yellow)

    yellow_in_poly = cv2.bitwise_and(yellow_mask, local_mask)
    return (cv2.countNonZero(yellow_in_poly) / total_pixels) >= CONFIG["YELLOW_AREA_RATIO"]

def process_spatio_temporal_smart(valid_polys, prev_small_mask, accum_small_map, orig_shape):
    """
    [경우의 수 분기 필터링]
    Case 1 (하단 진입): 화면 맨 아래(발밑)에서 시작되는 새 블록 -> 즉시 승격
    Case 2 (연속성): 이전 마스크 영역과 닿아있는 블록 -> 즉시 수용
    Case 3 (고립 노이즈): 중앙/상단 뜬금없는 곳에 홀로 튀어나온 조각 -> 후보군 보류 후 차단
    """
    h, w = orig_shape[:2]
    scale = CONFIG["FILTER_DOWNSCALE"]
    sh, sw = max(1, int(h * scale)), max(1, int(w * scale))
    roi_y_small = int(sh * CONFIG["ROI_TOP_RATIO"])
    min_area_small = CONFIG["MIN_CONTOUR_AREA"] * (scale ** 2)

    raw_small = np.zeros((sh, sw), dtype=np.uint8)

    # 이전에 확립된 경로가 아예 없는 초기 상태인 경우
    if prev_small_mask is None or cv2.countNonZero(prev_small_mask) < min_area_small:
        for pts in valid_polys:
            s_pts = (pts * scale).astype(np.int32).reshape(-1, 1, 2)
            # 초기 진입 시에는 화면 하단(발밑 25% 영역)에 닿아있는 블록만 먼저 신뢰
            bx, by, bw, bh = cv2.boundingRect(s_pts)
            if (by + bh) >= (sh * 0.75):
                cv2.fillPoly(raw_small, [s_pts], 255)
    else:
        # 허용 반경(Spatial Gate) 생성
        margin_s = max(2, int(CONFIG["SPATIAL_GATE_MARGIN"] * scale))
        gate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_s * 2 + 1, margin_s * 2 + 1))
        allowed_zone = cv2.dilate(prev_small_mask, gate_kernel)

        for pts in valid_polys:
            s_pts = (pts * scale).astype(np.int32)
            bx, by, bw, bh = cv2.boundingRect(s_pts)
            bx1, by1 = max(0, bx), max(0, by)
            bx2, by2 = min(sw, bx + bw), min(sh, by + bh)
            
            if bx2 <= bx1 or by2 <= by1:
                continue

            poly_area = cv2.contourArea(s_pts)
            zone_crop = allowed_zone[by1:by2, bx1:bx2]
            
            # --- [경우의 수 판별 로직] ---
            is_connected_to_prev = cv2.countNonZero(zone_crop) > 0  # Case 2: 이전 경로와 연결됨
            is_entering_from_bottom = (by + bh) >= (sh * 0.82)      # Case 1: 화면 맨 아래 발밑에서 진입
            is_large_enough = poly_area > (min_area_small * 4.0)    # 충분히 묵직한 크기의 블록
            
            if is_connected_to_prev or is_entering_from_bottom or is_large_enough:
                # 정상적인 블록으로 판정하여 마스크에 편입
                cv2.fillPoly(raw_small, [s_pts.reshape(-1, 1, 2)], 255)
            else:
                # Case 3: 엉뚱한 위치에 홀로 툭 튀어나온 1회성 노이즈 -> 이번 프레임에서는 무시(폐기)
                pass

    # 원거리 차단 영역 적용
    raw_small[:roi_y_small, :] = 0

    # 비대칭 시간 누적(EMA) 적용
    curr_float = (raw_small > 0).astype(np.float32)
    alpha = CONFIG["TEMPORAL_ALPHA"]
    decay = CONFIG["TEMPORAL_DECAY"]

    if prev_small_mask is not None:
        has_history = (prev_small_mask > 0).astype(np.float32)
        effective_decay = np.where(has_history > 0, decay, 0.5) 
    else:
        effective_decay = 0.5

    update_mask = (curr_float > 0)
    accum_small_map = np.where(
        update_mask, 
        (alpha * curr_float) + ((1.0 - alpha) * accum_small_map),
        accum_small_map * (1.0 - effective_decay)
    )
    accum_small_map = np.clip(accum_small_map, 0.0, 1.0)

    stable_small = np.where(accum_small_map >= CONFIG["TEMPORAL_THRESH"], 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    stable_small = cv2.morphologyEx(stable_small, cv2.MORPH_CLOSE, kernel)

    stable_full = cv2.resize(stable_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return stable_full, stable_small, accum_small_map

def get_vector_angle_diff(p1, p2, p3):
    v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float32)
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]], dtype=np.float32)
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 < 5.0 or norm2 < 5.0:
        return 0.0

    cos_theta = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))

def analyze_contour_irregularity(cnt, frame_h):
    area = cv2.contourArea(cnt)
    if area < CONFIG["MIN_CONTOUR_AREA"]:
        return False, ""

    x, y, bw, bh = cv2.boundingRect(cnt)
    cy = y + bh / 2.0
    aspect_ratio = max(bw, bh) / max(1.0, min(bw, bh))
    if cy > (frame_h * CONFIG["ROI_TOP_RATIO"]) and (aspect_ratio < CONFIG["DISCONNECT_AR_RATIO"]): #  or bh < bw * 0.5
        return True, "DISCONNECTED / END"

    local_mask = np.zeros((bh, bw), dtype=np.uint8)
    shifted_cnt = cnt - [x, y]
    cv2.fillPoly(local_mask, [shifted_cnt], 255)

    num_slices = 4
    slice_h = bh // num_slices
    centers = []
    slice_widths = []

    if slice_h >= 6:
        for i in range(num_slices):
            y1 = i * slice_h
            y2 = (i + 1) * slice_h if i < num_slices - 1 else bh
            strip = local_mask[y1:y2, :]
            xs = np.where(strip > 0)[1]
            if len(xs) > 0:
                centers.append((float(np.mean(xs)) + x, float((y1 + y2) / 2.0) + y))
                slice_widths.append(float(np.max(xs) - np.min(xs)))

    max_bend_angle = 0.0
    if len(centers) >= 3:
        for i in range(len(centers) - 2):
            ang = get_vector_angle_diff(centers[i], centers[i + 1], centers[i + 2])
            if ang > max_bend_angle:
                max_bend_angle = ang

    if max_bend_angle >= CONFIG["TURN_ANGLE_THRESHOLD"]:
        return True, f"TURN ({max_bend_angle:.0f} deg)"

    if len(slice_widths) >= 3:
        median_w = max(10.0, float(np.median(slice_widths)))
        if float(np.max(slice_widths)) > median_w * CONFIG["BRANCH_WIDTH_RATIO"]:
            return True, "BRANCH / BULGE"

    return False, f"STRAIGHT ({max_bend_angle:.0f} deg)"

def check_obstacle_hazard(tactile_mask, box):
    x1, y1, x2, y2 = box
    h = y2 - y1
    foot_y1, foot_y2 = int(y2 - h * 0.15), y2
    foot_area = tactile_mask[foot_y1:foot_y2, x1:x2]
    if foot_area.size == 0:
        return False
    return (cv2.countNonZero(foot_area) / foot_area.size) > 0.10

def run_verification(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[오류] 영상을 열 수 없습니다: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    
    # 1배속 프레임 간격 및 초당 탐지 횟수 기반 Stride 자동 계산
    frame_interval = (1.0 / fps) / max(0.1, CONFIG["PLAYBACK_SPEED"])
    frame_stride = max(1, int(round(fps / CONFIG["DETECT_PER_SEC"])))
    print(f"[알림] 원본 FPS: {fps:.1f} -> {frame_stride}프레임마다 1회 탐지 (초당 {CONFIG['DETECT_PER_SEC']}회)")

    win_name = "Spatio-Temporal Tactile Verifier (2Hz Detection)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, 450, 800)

    frame_idx = 0
    accum_small_map = None
    prev_small_mask = None
    cached_contours_info = []
    cached_hazards = []
    has_active_block = False

    # 프레임 카운터 방식 대신 시간 기준 추론 주기 설정
    detect_interval = 1.0 / CONFIG["DETECT_PER_SEC"]  # 초당 탐지 간격 (기본 2Hz = 0.5초)
    last_detect_time = 0.0                            # 마지막으로 추론한 시각 기록

    while cap.isOpened():
        t_start = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        roi_y_limit = int(h * CONFIG["ROI_TOP_RATIO"])

        if accum_small_map is None:
            sh = max(1, int(h * CONFIG["FILTER_DOWNSCALE"]))
            sw = max(1, int(w * CONFIG["FILTER_DOWNSCALE"]))
            accum_small_map = np.zeros((sh, sw), dtype=np.float32)

        # [시간 독립적 판단] 마지막 추론 후 0.5초(detect_interval)가 지났을 때만 추론 실행
        current_time = time.time()
        if (current_time - last_detect_time) >= detect_interval:
            last_detect_time = current_time  # 기준 시각 갱신

            t_res = tactile_model.predict(
                frame, imgsz=640, conf=CONFIG["TACTILE_CONF"], agnostic_nms=True, verbose=False, device='cuda'
            )[0]
            
            o_res = obstacle_model.predict(
                frame, imgsz=640, conf=CONFIG["OBSTACLE_CONF"], classes=OBSTACLE_CLASSES, verbose=False, device='cuda'
            )[0]

            valid_polys = []
            if t_res.masks is not None:
                for poly in t_res.masks.xy:
                    if len(poly) >= 6:
                        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
                        if is_yellow_tactile_fast(frame, pts):
                            valid_polys.append(pts)

            stable_mask, prev_small_mask, accum_small_map = process_spatio_temporal_smart(
                valid_polys, prev_small_mask, accum_small_map, (h, w)
            )

            cached_contours_info = []
            has_active_block = cv2.countNonZero(stable_mask) > 0
            if has_active_block:
                contours, _ = cv2.findContours(stable_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) < CONFIG["MIN_CONTOUR_AREA"]:
                        continue
                    is_irr, reason = analyze_contour_irregularity(cnt, h)
                    cached_contours_info.append((cnt, is_irr, reason))

            cached_hazards = []
            if o_res.boxes is not None:
                boxes = o_res.boxes.xyxy.cpu().numpy().astype(int)
                clss = o_res.boxes.cls.cpu().numpy().astype(int)
                for i, box in enumerate(boxes):
                    cname = obstacle_model.names.get(clss[i], "obstacle")
                    if check_obstacle_hazard(stable_mask, box):
                        cached_hazards.append((box, cname))

        # 화면 출력용 리사이즈 및 오버레이 렌더링
        vis_h, vis_w = 540, 960
        annotated = cv2.resize(frame, (vis_w, vis_h), interpolation=cv2.INTER_LINEAR)
        sx, sy = vis_w / w, vis_h / h
        vis_roi_y = int(roi_y_limit * sy)

        cv2.line(annotated, (0, vis_roi_y), (vis_w, vis_roi_y), (100, 100, 100), 1, cv2.LINE_AA)

        if has_active_block and cached_contours_info:
            overlay = annotated.copy()
            for cnt, is_irr, reason in cached_contours_info:
                scaled_cnt = (cnt * [sx, sy]).astype(np.int32)
                cv2.fillPoly(overlay, [scaled_cnt], (0, 255, 255))

            cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)

            for cnt, is_irr, reason in cached_contours_info:
                scaled_cnt = (cnt * [sx, sy]).astype(np.int32)
                if is_irr:
                    cv2.drawContours(annotated, [scaled_cnt], -1, (0, 0, 255), 3)
                    x, y, bw, bh = cv2.boundingRect(scaled_cnt)
                    cv2.putText(annotated, reason, (x, max(20, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                else:
                    cv2.drawContours(annotated, [scaled_cnt], -1, (0, 255, 0), 2)
        else:
            cv2.putText(annotated, "NO TACTILE DETECTED", (25, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 2, cv2.LINE_AA)

        for box, cname in cached_hazards:
            bx1, by1, bx2, by2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(annotated, f"HAZARD: {cname}", (bx1, max(20, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cv2.imshow(win_name, annotated)

        elapsed = time.perf_counter() - t_start
        wait_ms = max(1, int((frame_interval - elapsed) * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_verification("test_video/test_walking_30fps_5.mp4")