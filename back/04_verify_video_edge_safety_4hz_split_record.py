# 04_verify_video_edge.py  (온디바이스 경량화 버전 + 결과 영상 저장)
#
# 모델 변환 예시 (타깃 기기에서 1회만 실행):
#   YOLO("tactile.pt").export(format="engine", quantize=16, imgsz=(384, 640))   # Jetson (8.4.80 미만이면 half=True)
#   YOLO("yolo11n.pt").export(format="engine", quantize=16, imgsz=(320, 640))
#   YOLO("tactile.pt").export(format="ncnn", imgsz=(384, 640))                # Android / RPi
# ※ export imgsz 와 CONFIG 의 *_IMGSZ 는 반드시 같아야 합니다 (engine/ncnn 은 고정 입력).
#
# 영상 저장: CONFIG["SAVE_VIDEO"] 에 경로를 지정하면 화면에 보이는 결과(오버레이 포함)를 mp4로 저장.
#            종료는 반드시 'q' (또는 영상 끝까지 재생)로 해야 파일이 정상적으로 닫힘.

import os
import threading
import queue
import time
import traceback
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import ultralytics
from ultralytics import YOLO

def _precision_kwargs(use_fp16):
    """ultralytics >= 8.4.80 은 half 대신 quantize 를 사용 (half 는 경고 출력)."""
    if not use_fp16:
        return {}
    try:
        ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    except ValueError:
        ver = (0, 0, 0)
    return {"quantize": 16} if ver >= (8, 4, 80) else {"half": True}

# =============================================================================
CONFIG = {
    # --- 입력 ---
    "SOURCE": "test_video/test_walking_30fps_5.mp4",   # 카메라는 0, 1 ... (int) -> 실시간 모드
    "CAM_WIDTH": None, "CAM_HEIGHT": None, "CAM_FPS": None,   # 카메라 해상도/FPS 지정 (예: 1280, 720, 30)
    "DEBUG_SHOW": True,         # 배포 시 False -> imshow/오버레이 전부 생략
    "SAVE_VIDEO": "output/result.mp4",   # 결과 영상 저장 경로. None 이면 저장 안 함 (DEBUG_SHOW=False 여도 저장 가능)
    "PROFILE": True,            # 구간별 시간 출력
    "WARMUP": False,            # True: 시작 시 더미 추론으로 미리 워밍업 (끄면 첫 탐지만 느림)
    "MAX_LAG_SEC": 0.30,        # 파일 재생이 이 시간 이상 뒤처질 때만 표시 프레임을 건너뜀 (작은 멈칫은 따라잡기)
                                # ※ SAVE_VIDEO 사용 중에는 프레임을 건너뛰지 않음

    # --- 모델 ---
    "TACTILE_WEIGHT_PATH": r"runs/segment/runs/segment/tactile_unified_v1/weights/best.pt",
    "OBSTACLE_WEIGHT_PATH": "yolo11n.pt",
    "TACTILE_IMGSZ": (384, 640),     # (h, w)  하단 50% crop 입력용 직사각형
    "OBSTACLE_IMGSZ": (320, 640),
    "TACTILE_CONF": 0.25,
    "NEIGHBOR_CONF_RELAX": 0.5,      # 수용된 블록에 맞닿은 후보는 confidence 기준을 이 배율로 완화 (모델은 이 값까지 낮춰 추론)
    "DEBUG_RAW_CONF": 0.05,          # DEBUG_SHOW 일 때만: 이 값까지 낮춰 추론해 탈락 후보(LOW)를 회색으로 표시
    "TACTILE_IOU": 0.80,             # NMS IoU. 평행한 인접 블록은 박스가 많이 겹쳐 기본값(0.7)이면 하나가 지워질 수 있음
    "MASK_SMALL_THRESH": 0.30,       # small 해상도 축소 시 마스크 임계값 (0.5는 가는 블록이 사라짐)
    "OBSTACLE_CONF": 0.40,
    "OBSTACLE_EVERY_N": 1,
    "OBSTACLE_CLASSES": None,          # 사전학습 COCO의 기존 80개 클래스 사용 (커스텀 클래스/학습 없음)
    "OBSTACLE_REPORT_ALL": True,     # STOP 시 주변 객체 맥락 안내를 위해 탐지 결과를 보존
    "SPEAK_ANNOUNCEMENTS": True,     # pyttsx3 설치 시 음성 안내, 없으면 콘솔 로그만 출력
    "RELEASE_CLEAR_FRAMES": 3,       # (하위 호환) 연속 정상 프레임 수
    "STOP_CLEAR_TIMEOUT_SEC": 2.0,   # STOP 이벤트가 사라지고 유효 경로가 유지되면 이 시간 후 CONTINUE
    "DETECT_PER_SEC": 4.0,         # 4Hz = 250ms 예산 (30fps 기준 평균 7.5프레임 간격)

    # --- ROI / 색상 게이트 ---
    "TACTILE_ROI_TOP": 0.50,         # 점자블록: 화면 하단 50% 만 (y 0.50 ~ 1.00)
    "OBSTACLE_ROI_BOTTOM": 0.85,     # 장애물: 화면 상단 85% 만 (y 0.00 ~ 0.85)
    "HSV_H_MIN": 12, "HSV_H_MAX": 42, "HSV_S_MIN": 22, "HSV_V_MIN": 40,
    "YELLOW_AREA_RATIO": 0.20,       # 인스턴스 픽셀 중 노란색 비율 (0.06은 야간 조명에서 거의 다 통과)
    "MAX_INST_AREA_RATIO": 0.40,     # 인스턴스가 점자블록 ROI의 40% 초과 -> 바닥 전체 오탐으로 보고 폐기

    # --- 기하 판별 (값은 풀해상도 픽셀 기준, 내부에서 scale 보정) ---
    "MIN_CONTOUR_AREA": 400,
    "TURN_ANGLE_THRESHOLD": 20.0,
    "BRANCH_WIDTH_RATIO": 1.55,      # 원근(멀수록 좁아짐) 추세를 뺀 뒤의 폭 배율
    "BRANCH_MIN_EXCESS_PX": 4,       # small 해상도 기준 추세 대비 최소 초과 폭(px). 작은 노이즈 방지
    "IRR_CONFIRM_MIN": 2,            # 같은 이상 종류가 최근 IRR_CONFIRM_WINDOW 번의 탐지 중
    "IRR_CONFIRM_WINDOW": 3,         #   IRR_CONFIRM_MIN 번 이상 나와야 보고 (1회성 오탐 제거)
    "DISCONNECT_AR_RATIO": 1.00,

    # --- 공간 게이트 ---
    "SPATIAL_GATE_MARGIN": 120,
    "SAME_FRAME_MARGIN": 60,         # 같은 프레임에서 수용된 블록과 이 거리 이내면 즉시 수용 (풀해상도 px)
    "NEIGHBOR_COLOR_RELAX": 0.5,     # 수용된 블록에 맞닿은 후보는 색상 기준을 이 배율로 완화
    "FILTER_DOWNSCALE": 0.15,        # 후처리 전부 이 해상도에서 수행
}
# =============================================================================



class SpeechAnnouncer:
    """선택적 TTS. pyttsx3가 없거나 초기화에 실패하면 콘솔 안내만 사용한다."""
    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self.engine = None
        self.jobs = queue.Queue()
        self.thread = None
        if self.enabled:
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()

    def _worker(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
        except Exception as exc:
            print(f"[TTS] 음성 엔진을 사용할 수 없습니다: {exc}")
            self.enabled = False
            return
        while True:
            msg = self.jobs.get()
            if msg is None:
                break
            try:
                self.engine.say(msg)
                self.engine.runAndWait()
            except Exception as exc:
                print(f"[TTS] 음성 출력 실패: {exc}")

    def say(self, message):
        if self.enabled:
            self.jobs.put(message)


class SafetyStateManager:
    """STOP 이벤트가 사라지고 유효 경로가 일정 시간 유지되면 자동 재개한다."""
    MANUAL_REASONS = {
        "PERCEPTION_UNCERTAIN", "TURN_DECISION", "BULGE_UNCERTAIN",
        "PATH_END", "TRAFFIC_CONTROL_UNKNOWN", "SERVICE_INTERACTION",
    }
    PRIORITY = {
        "PERCEPTION_UNCERTAIN": 0,
        "OBSTACLE_HAZARD": 10,
        "PATH_END": 20,
        "TRAFFIC_CONTROL_UNKNOWN": 20,
        "TURN_DECISION": 30,
        "SERVICE_INTERACTION": 40,
        "BULGE_UNCERTAIN": 50,
    }

    def __init__(self, clear_frames=3, clear_timeout_sec=2.0):
        self.clear_frames = max(1, int(clear_frames))
        self.clear_timeout_sec = max(0.0, float(clear_timeout_sec))
        self.state = "CONTINUE"
        self.reason = "CLEAR_PATH"
        self.clear_count = 0
        self.clear_since = None
        self.manual_resume_requested = False
        self.episode = 0

    def request_manual_resume(self):
        self.manual_resume_requested = True

    def reset(self):
        self.state = "CONTINUE"
        self.reason = "CLEAR_PATH"
        self.clear_count = 0
        self.clear_since = None
        self.manual_resume_requested = False
        self.episode = 0

    def update(self, events, clear_path):
        now = time.monotonic()
        previous_state, previous_reason = self.state, self.reason
        stop_events = [e for e in events if e.get("requires_stop", False)]
        chosen = min(stop_events, key=lambda e: self.PRIORITY.get(e["reason"], 0)) if stop_events else None

        # 수동 재개는 사용자가 요청했을 때, 현재 STOP 이벤트가 없고 경로가 유효하면 즉시 허용
        if self.manual_resume_requested:
            if chosen is None and clear_path:
                self.state = "CONTINUE"
                self.reason = "CLEAR_PATH"
                self.clear_count = 0
                self.clear_since = None
            self.manual_resume_requested = False

        if chosen is not None:
            # STOP 이벤트가 계속 관측되는 동안에는 타이머를 매번 초기화한다.
            self.state = "STOP_LATCHED"
            self.reason = chosen["reason"]
            self.clear_count = 0
            self.clear_since = None
            if previous_state != "STOP_LATCHED":
                self.episode += 1
        elif self.state == "STOP_LATCHED":
            # STOP 이벤트가 사라졌더라도 점자블록 경로가 유효한 상태가 일정 시간 유지되어야 재개.
            # 점자블록 미검출(clear_path=False) 상태에서는 타이머를 진행하지 않아 안전하게 정지 유지.
            if clear_path:
                if self.clear_since is None:
                    self.clear_since = now
                self.clear_count += 1
                if now - self.clear_since >= self.clear_timeout_sec:
                    self.state = "CONTINUE"
                    self.reason = "CLEAR_PATH"
                    self.clear_count = 0
                    self.clear_since = None
            else:
                self.clear_count = 0
                self.clear_since = None

        return {
            "action": "STOP" if self.state == "STOP_LATCHED" else "CONTINUE",
            "state": self.state,
            "reason": self.reason,
            "priority": self.PRIORITY.get(self.reason, 999),
            "source_event_ids": [e.get("event_id") for e in stop_events],
            "active_events": [e.get("reason") for e in stop_events],
            "changed": (self.state != previous_state or self.reason != previous_reason),
            "episode": self.episode,
        }


class TactilePipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        cuda = torch.cuda.is_available()
        self.device = 0 if cuda else "cpu"

        self.tactile = YOLO(cfg["TACTILE_WEIGHT_PATH"], task="segment")
        self.obstacle = YOLO(cfg["OBSTACLE_WEIGHT_PATH"], task="detect")
        self.prec_t = _precision_kwargs(cuda and str(cfg["TACTILE_WEIGHT_PATH"]).endswith(".pt"))
        self.prec_o = _precision_kwargs(cuda and str(cfg["OBSTACLE_WEIGHT_PATH"]).endswith(".pt"))

        self.lower_yellow = np.array([cfg["HSV_H_MIN"], cfg["HSV_S_MIN"], cfg["HSV_V_MIN"]], np.uint8)
        self.upper_yellow = np.array([cfg["HSV_H_MAX"], 255, 255], np.uint8)

        scale = cfg["FILTER_DOWNSCALE"]
        m = max(2, int(cfg["SPATIAL_GATE_MARGIN"] * scale))
        self.gate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.pred_conf = cfg["TACTILE_CONF"] * cfg["NEIGHBOR_CONF_RELAX"]
        if cfg["DEBUG_SHOW"]:
            self.pred_conf = min(self.pred_conf, cfg["DEBUG_RAW_CONF"])
        ms = max(1, int(cfg["SAME_FRAME_MARGIN"] * scale))
        self.same_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ms + 1, 2 * ms + 1))

        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []          # [(box_full_frame_coords, name, conf)]
        self.times = {"tactile": 0.0, "obstacle": 0.0, "post": 0.0, "n": 0}

        self.irr_hist = deque(maxlen=max(1, cfg["IRR_CONFIRM_WINDOW"]))
        self.safety = SafetyStateManager(
            cfg.get("RELEASE_CLEAR_FRAMES", 3),
            cfg.get("STOP_CLEAR_TIMEOUT_SEC", 2.0),
        )
        self.speaker = SpeechAnnouncer(cfg.get("SPEAK_ANNOUNCEMENTS", False))
        self.last_announcement_key = None
        self.first_done = False
        if cfg["WARMUP"]:
            self._warmup()

    def reset(self):
        """워밍업 프레임의 상태를 지움 (이전 마스크/장애물 캐시/프로파일)."""
        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []
        self.irr_hist.clear()
        self.safety.reset()
        self.last_announcement_key = None
        self.times = {"tactile": 0.0, "obstacle": 0.0, "post": 0.0, "n": 0}

    # ------------------------------------------------------------------ 준비
    def _warmup(self):
        c = self.cfg
        dummy = np.zeros((c["TACTILE_IMGSZ"][0], c["TACTILE_IMGSZ"][1], 3), np.uint8)
        self.tactile.predict(dummy, imgsz=list(c["TACTILE_IMGSZ"]), verbose=False,
                             device=self.device, **self.prec_t)
        self.obstacle.predict(dummy, imgsz=list(c["OBSTACLE_IMGSZ"]), verbose=False,
                              device=self.device, **self.prec_o)

    # ------------------------------------------------------------ 마스크 추출
    @staticmethod
    def _instances_small(res, orig_hw, small_hw, thresh=0.5):
        """masks.data(letterbox 입력 해상도)에서 패딩 제거 후 small 해상도 bool 마스크 (N,sh,sw)로.
        폴리곤 변환(masks.xy)을 쓰지 않아 CPU 부담이 없음."""
        if res.masks is None or len(res.masks) == 0:
            return None
        data = res.masks.data
        ih, iw = data.shape[1:]
        h0, w0 = orig_hw
        gain = min(ih / h0, iw / w0)
        nw, nh = int(round(w0 * gain)), int(round(h0 * gain))
        top = int(round((ih - nh) / 2 - 0.1))
        left = int(round((iw - nw) / 2 - 0.1))
        data = data[:, top:top + nh, left:left + nw].float().unsqueeze(0)
        small = F.interpolate(data, size=small_hw, mode="area")[0] > thresh
        return small.cpu().numpy()

    # --------------------------------------------------------------- 색상 게이트
    def _color_gate(self, inst, small_bgr, confs):
        """반환: (통과 마스크 (K,sh,sw), 폐기 목록 [(mask, 사유)])"""
        c = self.cfg
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow) > 0
        n = inst.shape[0]
        flat = inst.reshape(n, -1)
        areas = flat.sum(1)
        area_ratio = areas / float(flat.shape[1])
        yel_ratio = (flat & yellow.reshape(1, -1)).sum(1) / np.maximum(areas, 1)

        keep = np.zeros(n, bool)
        rejected = []                      # [(idx, mask, 사유, 구제 가능 여부)]
        for i in range(n):
            if areas[i] == 0:
                continue
            tag = f"y{yel_ratio[i]:.2f} c{confs[i]:.2f}"
            if area_ratio[i] > c["MAX_INST_AREA_RATIO"]:
                rejected.append((i, inst[i], f"BIG {area_ratio[i]:.2f} {tag}", False))
                continue
            low_conf = confs[i] < c["TACTILE_CONF"]
            bad_color = yel_ratio[i] < c["YELLOW_AREA_RATIO"]
            if not (low_conf or bad_color):
                keep[i] = True
            else:
                why = "+".join(t for t, f in (("LOWCONF", low_conf), ("COLOR", bad_color)) if f)
                rejected.append((i, inst[i], f"{why} {tag}", True))

        # 수용된 블록에 맞닿은(분기/평행) 후보는 confidence·색상 기준을 완화해서 구제
        if keep.any():
            zone = cv2.dilate(inst[keep].any(0).astype(np.uint8) * 255, self.same_kernel) > 0
            relax_color = c["YELLOW_AREA_RATIO"] * c["NEIGHBOR_COLOR_RELAX"]
            relax_conf = c["TACTILE_CONF"] * c["NEIGHBOR_CONF_RELAX"]
            still = []
            for idx, m, why, rescuable in rejected:
                if (rescuable and yel_ratio[idx] >= relax_color
                        and confs[idx] >= relax_conf and (m & zone).any()):
                    keep[idx] = True
                else:
                    still.append((idx, m, why, rescuable))
            rejected = still
        return inst[keep], [(m, why) for _, m, why, _ in rejected]

    # --------------------------------------------------------------- 공간 게이트
    def _spatial_gate(self, valid, sh, sw, full_h_small):
        """반환: (stable 마스크, 폐기 목록 [(mask, 사유)])"""
        c = self.cfg
        scale = c["FILTER_DOWNSCALE"]
        min_area = c["MIN_CONTOUR_AREA"] * scale ** 2
        band_init = 0.25 * full_h_small      # 화면 하단 25%
        band_enter = 0.18 * full_h_small     # 화면 하단 18%

        n = len(valid)
        no_prev = self.prev_small is None or cv2.countNonZero(self.prev_small) < min_area
        allowed = None if no_prev else cv2.dilate(self.prev_small, self.gate_kernel)

        boxes, ok = [], np.zeros(n, bool)
        for i, m in enumerate(valid):
            rows = np.flatnonzero(m.any(1))
            cols = np.flatnonzero(m.any(0))
            if rows.size == 0:
                boxes.append(None)
                continue
            y1, y2 = rows[0], rows[-1] + 1
            x1, x2 = cols[0], cols[-1] + 1
            boxes.append((y1, y2, x1, x2))
            if no_prev:
                ok[i] = y2 >= sh - band_init
            else:
                connected = allowed[y1:y2, x1:x2].any()
                from_bottom = y2 >= sh - band_enter
                large = m.sum() > min_area * 4.0
                ok[i] = connected or from_bottom or large

        # 2차: 같은 프레임에서 수용된 블록과 맞닿은 블록은 이전 프레임 없이도 즉시 수용
        #      (직진 블록 옆에 평행 블록이 새로 나타나도 한 템포 늦지 않게)
        for _ in range(2):
            if not ok.any():
                break
            acc = np.zeros((sh, sw), np.uint8)
            for i in np.flatnonzero(ok):
                acc[valid[i]] = 255
            zone = cv2.dilate(acc, self.same_kernel) > 0
            changed = False
            for i in np.flatnonzero(~ok):
                if boxes[i] is not None and (valid[i] & zone).any():
                    ok[i] = True
                    changed = True
            if not changed:
                break

        raw = np.zeros((sh, sw), np.uint8)
        rejected = []
        for i in range(n):
            if ok[i]:
                raw[valid[i]] = 255
            elif boxes[i] is not None:
                rejected.append((valid[i], "ISOLATED"))

        stable = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, self.close_kernel)
        return stable, rejected

    # ------------------------------------------------------------------ 기하 분석
    @staticmethod
    def _bulge(ys, ws, floor):
        """폭(ws)을 y의 1차식으로 근사(원근 추세)하고, 가장 튀는 슬라이스의 (실측/예측 비, 초과 px)를 반환."""
        if len(ws) < 4:
            return 1.0, 0.0
        ys, ws = np.asarray(ys), np.asarray(ws)
        pred = np.polyval(np.polyfit(ys, ws, 1), ys)
        k = int(np.argmax(ws - pred))                      # 가장 크게 튀는 슬라이스
        m = np.ones(len(ws), bool)
        m[k] = False
        pred_k = max(float(np.polyval(np.polyfit(ys[m], ws[m], 1), ys[k])), floor)
        return float(ws[k] / pred_k), float(ws[k] - pred_k)

    def _analyze(self, cnt):
        c = self.cfg
        scale = c["FILTER_DOWNSCALE"]
        if cv2.contourArea(cnt) < c["MIN_CONTOUR_AREA"] * scale ** 2:
            return False, ""

        x, y, bw, bh = cv2.boundingRect(cnt)
        local = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(local, [cnt - [x, y]], 255)

        # 더 많은 세로 구간으로 중심선 방향 변화를 관찰해 완만한 굴곡도 포착
        n_slices = 6
        slice_h = bh // n_slices
        centers, widths = [], []
        if slice_h >= max(2, int(round(6 * scale))):
            for i in range(n_slices):
                a = i * slice_h
                b = (i + 1) * slice_h if i < n_slices - 1 else bh
                xs = np.nonzero(local[a:b])[1]
                if xs.size:
                    centers.append((float(xs.mean()) + x, (a + b) / 2.0 + y))
                    widths.append(float(xs.max() - xs.min()))

        min_norm = max(1.0, 5.0 * scale)
        max_bend = 0.0
        for i in range(len(centers) - 2):
            v1 = np.subtract(centers[i + 1], centers[i])
            v2 = np.subtract(centers[i + 2], centers[i + 1])
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 < min_norm or n2 < min_norm:
                continue
            cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            max_bend = max(max_bend, float(np.degrees(np.arccos(cos))))

        if max_bend >= c["TURN_ANGLE_THRESHOLD"]:
            return True, f"TURN_CANDIDATE ({max_bend:.0f} deg)"

        # 폭 이상: 원근 때문에 가까운 쪽이 넓은 건 정상이므로, 폭의 '선형 추세'를 빼고 비교
        n_w = 6
        wh = bh // n_w
        if wh >= 2:
            w_ys, w_ws = [], []
            for i in range(n_w):
                a = i * wh
                b = (i + 1) * wh if i < n_w - 1 else bh
                xs = np.nonzero(local[a:b])[1]
                if xs.size >= 2:
                    w_ys.append((a + b) / 2.0)
                    w_ws.append(float(xs.max() - xs.min() + 1))
            ratio, excess = self._bulge(w_ys, w_ws, floor=max(3.0, 10.0 * scale))
            if ratio > c["BRANCH_WIDTH_RATIO"] and excess >= c["BRANCH_MIN_EXCESS_PX"]:
                return True, f"BULGE_CANDIDATE ({ratio:.2f}x, +{excess:.1f}px)"

        return False, f"STRAIGHT ({max_bend:.0f} deg)"

    # ------------------------------------------------------------------ 장애물
    @staticmethod
    def _hazard(stable_small, box, roi_y, scale):
        """box: 전체 프레임 좌표. 발밑(하단 15%) 영역을 점자블록 small 마스크 좌표로 변환해 겹침 계산."""
        sh, sw = stable_small.shape
        x1, y1, x2, y2 = box
        fy1_full = y2 - (y2 - y1) * 0.15
        fx1, fx2 = int(x1 * scale), int(np.ceil(x2 * scale))
        fy1 = int((fy1_full - roi_y) * scale)
        fy2 = int(np.ceil((y2 - roi_y) * scale))
        fx1, fx2 = max(0, fx1), min(sw, fx2)
        fy1, fy2 = max(0, fy1), min(sh, fy2)
        if fy2 <= fy1:
            fy1 = max(0, fy2 - 1)
        if fx2 <= fx1 or fy2 <= 0:          # 점자블록 ROI(하단 50%) 밖이면 겹침 없음
            return False
        foot = stable_small[fy1:fy2, fx1:fx2]
        return foot.size > 0 and (cv2.countNonZero(foot) / foot.size) > 0.10

    # ------------------------------------------------------------------ 메인
    def process(self, frame):
        c = self.cfg
        h, w = frame.shape[:2]
        scale = c["FILTER_DOWNSCALE"]
        roi_y = int(h * c["TACTILE_ROI_TOP"])
        obs_bottom = int(h * c["OBSTACLE_ROI_BOTTOM"])
        crop = frame[roi_y:]                       # 점자블록: 하단 50%
        obs_crop = frame[:obs_bottom]              # 장애물: 상단 85% (원점이 같아 오프셋 불필요)
        ch = h - roi_y
        sw, sh = max(1, int(w * scale)), max(1, int(ch * scale))

        # 1) 점자블록 세그멘테이션
        t0 = time.perf_counter()
        t_res = self.tactile.predict(
            crop, imgsz=list(c["TACTILE_IMGSZ"]), conf=self.pred_conf,
            agnostic_nms=True, iou=c["TACTILE_IOU"], verbose=False, device=self.device, **self.prec_t)[0]
        t1 = time.perf_counter()

        # 2) 장애물 (N회마다 1번, 사이에는 캐시된 박스 재사용)
        if self.detect_count % max(1, c["OBSTACLE_EVERY_N"]) == 0:
            o_res = self.obstacle.predict(
                obs_crop, imgsz=list(c["OBSTACLE_IMGSZ"]), conf=c["OBSTACLE_CONF"],
                classes=c["OBSTACLE_CLASSES"], verbose=False, device=self.device, **self.prec_o)[0]
            self.last_obstacles = []
            if o_res.boxes is not None and len(o_res.boxes):
                boxes = o_res.boxes.xyxy.cpu().numpy()
                clss = o_res.boxes.cls.cpu().numpy().astype(int)
                confs = o_res.boxes.conf.cpu().numpy()
                for b, k, cf in zip(boxes, clss, confs):
                    self.last_obstacles.append((b, self.obstacle.names.get(int(k), "obstacle"), float(cf)))
        self.detect_count += 1
        t2 = time.perf_counter()

        # 3) 후처리 (전부 small 해상도)
        stable = np.zeros((sh, sw), np.uint8)
        inst = self._instances_small(t_res, (ch, w), (sh, sw), c["MASK_SMALL_THRESH"])
        if inst is not None:
            small_bgr = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
            confs = t_res.boxes.conf.cpu().numpy()
            valid, rej = self._color_gate(inst, small_bgr, confs)
        else:
            valid, rej = np.zeros((0, sh, sw), bool), []
        stable, rej_sp = self._spatial_gate(valid, sh, sw, h * scale)
        self.prev_small = stable
        rejected = []
        for m, why in list(rej) + rej_sp:
            rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
            rejected.append({"reason": why,
                             "bbox": (int(cols[0] / scale), int(rows[0] / scale) + roi_y,
                                      int((cols[-1] + 1) / scale), int((rows[-1] + 1) / scale) + roi_y)})

        irregular, straight_regions, has_tactile = [], [], False
        if cv2.countNonZero(stable) > 0:
            has_tactile = True
            contours, _ = cv2.findContours(stable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                is_irr, reason = self._analyze(cnt)
                x, y, bw, bh = cv2.boundingRect(cnt)
                region_bbox = (int(x / scale), int(y / scale) + roi_y,
                               int((x + bw) / scale), int((y + bh) / scale) + roi_y)
                if is_irr:
                    irregular.append({
                        "reason": reason, "cat": reason.split()[0],
                        "bbox": region_bbox})
                elif reason.startswith("STRAIGHT"):
                    straight_regions.append({"reason": reason, "bbox": region_bbox})

        # 표시용 이상(irregular)은 최근 프레임에서 확인된 후보만 사용한다.
        # 안전 STOP은 아래에서 raw_irregular를 사용해 확인 대기 없이 반응한다.
        raw_irregular = list(irregular)
        self.irr_hist.append({it["cat"] for it in raw_irregular})
        confirmed = {cat for cat in self.irr_hist
                     if sum(cat in hset for hset in self.irr_hist) >= c["IRR_CONFIRM_MIN"]}
        irregular = [it for it in raw_irregular if it["cat"] in confirmed]

        hazards, obstacles = [], []
        for box, name, cf in self.last_obstacles:
            on_block = self._hazard(stable, box, roi_y, scale)
            item = {"name": name, "conf": round(cf, 2), "on_block": on_block,
                    "bbox": (int(box[0]), int(box[1]), int(box[2]), int(box[3]))}
            if on_block:
                hazards.append(item)
            if on_block or c["OBSTACLE_REPORT_ALL"]:
                obstacles.append(item)

        # 4) 관측 이벤트 생성. COCO 모델이 모르는 키오스크/발권기를 감지했다고 주장하지 않는다.
        events = []
        def add_event(reason, event_type, source, confidence=None, bbox=None, requires_stop=True):
            events.append({
                "event_id": f"{self.detect_count:08d}-{len(events):02d}",
                "type": event_type, "reason": reason, "source": source,
                "confidence": confidence, "bbox": bbox,
                "requires_stop": requires_stop,
            })

        if not has_tactile:
            add_event("PERCEPTION_UNCERTAIN", "NO_TACTILE", "tactile_segmentation", None)
        else:
            # 점자블록 마스크가 유효하고 굴곡/폭 이상 후보가 없으면 직진 이벤트를 기록한다.
            # 세부 형상 분석에서 straight_regions가 비어도 직진 이벤트가 누락되지 않도록 한다.
            # 주변 장애물은 별도 이벤트에서 STOP을 판단하므로 직진 이벤트와 공존할 수 있다.
            if not raw_irregular:
                straight_bbox = None
                if straight_regions:
                    largest_straight = max(
                        straight_regions,
                        key=lambda it: max(0, it["bbox"][2] - it["bbox"][0]) *
                                       max(0, it["bbox"][3] - it["bbox"][1]))
                    straight_bbox = largest_straight["bbox"]
                add_event("STRAIGHT_AHEAD", "STRAIGHT_PATH", "tactile_geometry",
                          None, straight_bbox, requires_stop=False)

        # STOP 조건: 방향/폭 이상은 확인 프레임 수를 기다리지 않고 즉시 이벤트화.
        # 화면 표시용 irregular는 기존처럼 IRR_CONFIRM_MIN으로 안정화한다.
        for it in raw_irregular:
            text_reason = it["reason"]
            if text_reason.startswith("TURN_CANDIDATE"):
                add_event("TURN_DECISION", "TURN_CANDIDATE", "tactile_geometry", None, it["bbox"])
            elif text_reason.startswith("BULGE_CANDIDATE"):
                add_event("BULGE_UNCERTAIN", "BULGE_CANDIDATE", "tactile_geometry", None, it["bbox"])

        for ob in hazards:
            add_event("OBSTACLE_HAZARD", "OBSTACLE", "yolo_coco", ob["conf"], ob["bbox"])

        # CONTINUE 조건은 STOP과 분리:
        # 유효한 점자블록 + 장애물 없음 + 원시 이상 후보도 없음일 때만
        # SafetyStateManager의 STOP_CLEAR_TIMEOUT_SEC 타이머를 진행한다.
        clear_path = bool(has_tactile and not hazards and not raw_irregular)
        decision = self.safety.update(events, clear_path)

        # STOP 시점에 이미 탐지된 주변 객체를 함께 안내. 동일 STOP에서는 반복 음성 출력을 억제.
        object_names = []
        contextual = []
        for ob in obstacles:
            x1, y1, x2, y2 = ob["bbox"]
            cx = (x1 + x2) / 2.0
            # 실제 점자블록 겹침을 우선하고, 그 외에는 화면 중앙·하단의 객체만 주변 맥락으로 사용
            if ob["on_block"] or (0.20 * w <= cx <= 0.80 * w and y2 >= 0.35 * h):
                contextual.append(ob)
        contextual.sort(key=lambda ob: (not ob["on_block"], -ob["bbox"][3]))
        for ob in contextual:
            name = ob["name"]
            if name not in object_names:
                object_names.append(name)
        ko_names = {
            "person": "사람", "bicycle": "자전거", "car": "자동차",
            "motorcycle": "오토바이", "traffic light": "신호등",
            "stop sign": "정지 표지판", "bench": "벤치",
        }
        nearby = [ko_names.get(n, n) for n in object_names[:3]]
        reason_text = {
            "PERCEPTION_UNCERTAIN": "점자블록 경로가 확인되지 않습니다. 정지하세요.",
            "OBSTACLE_HAZARD": "진행 경로에 장애물이 감지되었습니다. 정지하세요.",
            "TURN_DECISION": "경로 방향 확인이 필요합니다. 정지하세요.",
            "BULGE_UNCERTAIN": "점자블록 형상이 불확실합니다. 정지하세요.",
            "PATH_END": "경로 종료 가능성이 있습니다. 정지하세요.",
            "TRAFFIC_CONTROL_UNKNOWN": "통행 가능 여부를 확인할 수 없습니다. 정지하세요.",
            "SERVICE_INTERACTION": "서비스 기기 이용 여부를 확인하세요.",
        }
        announcement = ""
        if decision["action"] == "STOP":
            announcement = reason_text.get(decision["reason"], "안전 상태를 확인할 수 없습니다. 정지하세요.")
            if nearby:
                announcement += " 주변에서 " + ", ".join(nearby) + "이(가) 감지되었습니다."
            key = (decision["episode"], decision["reason"], tuple(nearby))
            if key != self.last_announcement_key:
                print(f"[안내] {announcement}")
                self.speaker.say(announcement)
                self.last_announcement_key = key
        else:
            self.last_announcement_key = None

        t3 = time.perf_counter()

        if c["PROFILE"] and self.first_done:       # 첫 호출(초기화 지연)은 평균에서 제외
            tm = self.times
            tm["tactile"] += t1 - t0
            tm["obstacle"] += t2 - t1
            tm["post"] += t3 - t2
            tm["n"] += 1
            if tm["n"] % 20 == 0:
                n = tm["n"]
                print(f"[PROFILE] tactile {tm['tactile']/n*1000:.1f}ms | "
                      f"obstacle {tm['obstacle']/n*1000:.1f}ms | post {tm['post']/n*1000:.1f}ms")

        self.first_done = True
        return {"has_tactile": has_tactile, "irregular": irregular, "hazards": hazards, "obstacles": obstacles, "rejected": rejected,
                "events": events, "decision": decision, "announcement": announcement,
                "stable_small": stable, "roi_y": roi_y, "obs_bottom": obs_bottom}


DISP_H = 540


def _prepare_layer(frame_shape, res):
    """탐지 결과가 바뀔 때 1회만: 표시 해상도의 점자블록 색 레이어 생성 (프레임마다 재계산 X)."""
    h, w = frame_shape[:2]
    s = DISP_H / h
    dw = int(w * s)
    roi_s = int(res["roi_y"] * s)
    layer = np.zeros((DISP_H, dw, 3), np.uint8)
    if res["has_tactile"]:
        m = cv2.resize(res["stable_small"], (dw, DISP_H - roi_s), interpolation=cv2.INTER_NEAREST)
        layer[roi_s:][m > 0] = (0, 255, 255)
    res["_layer"], res["_s"], res["_dw"] = layer, s, dw


def draw_debug(frame, res):
    if "_layer" not in res:
        _prepare_layer(frame.shape, res)
    s, dw = res["_s"], res["_dw"]
    vis = cv2.resize(frame, (dw, DISP_H), interpolation=cv2.INTER_LINEAR)
    vis = cv2.addWeighted(vis, 1.0, res["_layer"], 0.4, 0)      # 점자블록 영역 노란 틴트

    def sc(b):
        return int(b[0] * s), int(b[1] * s), int(b[2] * s), int(b[3] * s)

    if not res["has_tactile"]:
        cv2.putText(vis, "NO TACTILE", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 140), 1)
    decision = res.get("decision", {"action": "UNKNOWN", "reason": "NO_DECISION"})
    status_color = (0, 0, 255) if decision.get("action") == "STOP" else (0, 200, 0)
    cv2.putText(vis, f"{decision.get('action')} | {decision.get('reason')}",
                (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1)
    # cv2.line(vis, (0, int(res["roi_y"] * s)), (dw, int(res["roi_y"] * s)), (0, 200, 200), 1)
    # cv2.line(vis, (0, int(res["obs_bottom"] * s)), (dw, int(res["obs_bottom"] * s)), (200, 100, 0), 1)

    for rj in res["rejected"]:                     # 폐기된 점자블록 후보 (회색)
        x1, y1, x2, y2 = sc(rj["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(vis, "rej " + rj["reason"], (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    for it in res["irregular"]:
        x1, y1, x2, y2 = sc(it["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, it["reason"], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    for ob in res["obstacles"]:
        x1, y1, x2, y2 = sc(ob["bbox"])
        if ob["on_block"]:
            color, label = (0, 0, 255), f"HAZARD: {ob['name']} {ob['conf']}"
        else:
            color, label = (0, 140, 255), f"obstacle: {ob['name']} {ob['conf']}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis


def summarize(res):
    decision = res.get("decision")
    if decision:
        extras = [e.get("reason", e.get("type", "EVENT")) for e in res.get("events", [])]
        if extras:
            return f"{decision['action']}:{decision['reason']} | events={','.join(extras)}"
        return f"{decision['action']}:{decision['reason']}"
    parts = []
    if not res["has_tactile"]:
        parts.append("NO_TACTILE")
    parts += [i["reason"] for i in res["irregular"]]
    parts += [(f"HAZARD:{o['name']}" if o["on_block"] else f"OBSTACLE:{o['name']}") for o in res["obstacles"]]
    return ", ".join(parts) if parts else "STRAIGHT_OK"


# ------------------------------------------------------------------ 영상 저장 헬퍼
def render_frame(frame, res):
    """표시/저장용 프레임. 결과가 없어도 항상 같은 크기(DISP_H 높이)로 반환."""
    if res:
        return draw_debug(frame, res)
    fh, fw = frame.shape[:2]
    return cv2.resize(frame, (int(fw * DISP_H / fh), DISP_H))


def open_writer(path, w, h, fps):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print(f"[오류] 저장 파일을 열 수 없습니다: {path}")
        return None
    print(f"[알림] 영상 저장 시작: {path} ({w}x{h}, {fps:.1f}fps)")
    return writer


class LatestFrameReader:
    """카메라를 별도 스레드에서 계속 읽어 '가장 최신 프레임'만 보관.
    추론이 느려도 버퍼에 오래된 프레임이 쌓이지 않아 지연이 누적되지 않음."""

    def __init__(self, src, width=None, height=None, fps=None):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame, self.ts, self.seq = None, 0.0, 0
        self.stop = False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame, self.ts, self.seq = f, time.perf_counter(), self.seq + 1

    def latest(self):
        with self.lock:
            return self.frame, self.ts, self.seq

    def wait_first(self, timeout=5.0):
        t0 = time.perf_counter()
        while self.latest()[0] is None:
            if time.perf_counter() - t0 > timeout:
                return False
            time.sleep(0.01)
        return True

    def release(self):
        self.stop = True
        self.thread.join(timeout=1.0)
        self.cap.release()


def run_camera(cfg, debug):
    """실시간 모드: 캡처 스레드 + 추론 스레드(DETECT_PER_SEC) + 표시/저장(메인 스레드)."""
    win = "tactile-edge"
    save_path = cfg.get("SAVE_VIDEO")
    reader = LatestFrameReader(cfg["SOURCE"], cfg["CAM_WIDTH"], cfg["CAM_HEIGHT"], cfg["CAM_FPS"]).start()
    if not reader.wait_first(5.0):
        print(f"[오류] 카메라 프레임을 받을 수 없습니다: {cfg['SOURCE']}")
        reader.release()
        return

    f0, _, _ = reader.latest()
    print(f"[알림] 카메라 {f0.shape[1]}x{f0.shape[0]} | 실시간 {cfg['DETECT_PER_SEC']}Hz 탐지 (q 종료, c 재개 요청)")

    state = {"res": None, "status": "Loading models...", "pipe": None}
    stop = threading.Event()

    def worker():
        interval = 1.0 / cfg["DETECT_PER_SEC"]
        next_t, last_seq, last_msg = time.perf_counter(), -1, None
        lat_sum, lat_n = 0.0, 0
        try:
            t_load = time.perf_counter()
            pipe = TactilePipeline(cfg)              # 모델 로드도 백그라운드 (화면은 이미 라이브)
            state["pipe"] = pipe
            state["status"] = "Initializing..."
            print(f"[알림] 모델 로드 {time.perf_counter() - t_load:.1f}s (카메라는 이미 동작 중)")
            next_t = time.perf_counter()
            first = True
            while not stop.is_set():
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(min(0.005, next_t - now))
                    continue
                frame, ts, seq = reader.latest()
                if frame is None or seq == last_seq:
                    time.sleep(0.003)
                    continue
                last_seq = seq
                res = pipe.process(frame)
                state["res"] = res
                next_t = now + interval            # 추론이 더 오래 걸리면 바로 다음 프레임으로

                if first:                            # 첫 결과(초기화 지연 포함)는 지연 통계에서 제외
                    first = False
                else:
                    lat_sum += time.perf_counter() - ts  # 캡처 -> 결과 지연
                    lat_n += 1
                    if cfg["PROFILE"] and lat_n % 20 == 0:
                        print(f"[LATENCY] 캡처→결과 평균 {lat_sum / lat_n * 1000:.0f}ms")
                msg = summarize(res)
                if msg != last_msg:
                    print(f"[{seq:06d}] {msg}")
                    last_msg = msg
        except Exception:
            traceback.print_exc()
            stop.set()

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    writer = None
    rec_fps = float(cfg["CAM_FPS"] or 30)
    next_rec = None
    vis, shown = None, -1
    try:
        while not stop.is_set():
            frame, _, seq = reader.latest()

            # 새 프레임이 오면 화면 갱신 (표시 또는 저장이 필요할 때만 그림)
            if frame is not None and seq != shown and (debug or save_path):
                shown = seq
                vis = render_frame(frame, state["res"])
                if not state["res"]:                # 아직 첫 결과 전: 라이브 화면 + 상태 문구
                    cv2.putText(vis, state["status"], (15, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                if debug:
                    cv2.imshow(win, vis)

            # 저장: 카메라 프레임 간격이 불규칙하므로 고정 fps 타이머로 최신 화면을 기록
            if save_path and vis is not None:
                if writer is None:
                    writer = open_writer(save_path, vis.shape[1], vis.shape[0], rec_fps)
                    if writer is None:
                        save_path = None            # 열기 실패 -> 저장 포기, 나머지는 계속 동작
                    else:
                        next_rec = time.perf_counter()
                if writer is not None:
                    now = time.perf_counter()
                    if now - next_rec > 1.0:        # 너무 뒤처졌으면 따라잡기 대신 리셋 (중복 프레임 폭주 방지)
                        next_rec = now
                    while now >= next_rec:
                        writer.write(vis)
                        next_rec += 1.0 / rec_fps

            if debug:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c") and state.get("pipe") is not None:
                    state["pipe"].safety.request_manual_resume()
                    print("[안내] 재개 요청: 현재 프레임에서 유효한 경로와 위험 해제 여부를 확인합니다.")
            else:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=2.0)
        reader.release()
        if writer is not None:
            writer.release()
            print(f"[알림] 영상 저장 완료: {cfg.get('SAVE_VIDEO')}")
        cv2.destroyAllWindows()


def run(cfg):
    debug = cfg["DEBUG_SHOW"]
    win = "tactile-edge"
    source = cfg["SOURCE"]
    is_cam = isinstance(source, int)
    if is_cam:
        return run_camera(cfg, debug)
    if debug:                                   # 모델 로딩 동안에도 창을 먼저 띄움
        splash = np.zeros((540, 960, 3), np.uint8)
        cv2.putText(splash, "Loading models...", (260, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.imshow(win, splash)
        cv2.waitKey(1)

    t_load = time.perf_counter()
    pipe = TactilePipeline(cfg)
    print(f"[알림] 모델 로드 {time.perf_counter() - t_load:.1f}s")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[오류] 입력을 열 수 없습니다: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0
    step = fps / cfg["DETECT_PER_SEC"]          # 예: 30/4 = 7.5 -> 7,8프레임 교대로 정확히 4Hz
    frame_dt = 1.0 / fps
    print(f"[알림] FPS {fps:.1f} | 파일(평균 {step:.1f}프레임마다 탐지)")

    save_path = cfg.get("SAVE_VIDEO")
    writer = None
    idx, last_msg, next_idx = -1, None, 0.0
    last_res = None
    first_proc = True
    start = time.perf_counter()
    try:
        while True:
            if not cap.grab():                  # 디코딩만 (변환/복사 없음)
                break
            idx += 1
            now = time.perf_counter()

            due = idx >= next_idx
            if due:
                next_idx += step

            # 표시: 처리가 뒤처지면 건너뛰어 1배속 유지. 저장 중에는 모든 프레임을 처리해야 영상 길이가 맞음.
            show = False
            if save_path:
                show = True
            elif debug:
                show = ((now - start) - idx * frame_dt) < cfg["MAX_LAG_SEC"]
            if not (due or show):
                continue

            ok, frame = cap.retrieve()
            if not ok:
                break

            if due:
                last_res = pipe.process(frame)
                if first_proc:                  # 첫 추론의 초기화 지연을 재생 시계에서 제외 (초반 건너뜀 방지)
                    first_proc = False
                    start = time.perf_counter() - idx * frame_dt
                msg = summarize(last_res)
                if msg != last_msg:             # 상태가 바뀔 때만 출력/전달
                    print(f"[{idx:05d}] {msg}")
                    last_msg = msg

            if show:
                vis = render_frame(frame, last_res)
                if save_path:
                    if writer is None:
                        writer = open_writer(save_path, vis.shape[1], vis.shape[0], fps)
                        if writer is None:
                            save_path = None    # 열기 실패 -> 저장 포기
                    if writer is not None:
                        writer.write(vis)
                if debug:
                    cv2.imshow(win, vis)
                    if save_path:               # 저장 중엔 실시간 속도에 맞추지 않고 최대한 빨리 처리
                        wait = 1
                    else:                       # 영상 시간에 맞춰 대기 (앞서가지 않도록)
                        ahead = idx * frame_dt - (time.perf_counter() - start)
                        wait = max(1, int(ahead * 1000))
                    key = cv2.waitKey(wait) & 0xFF
                    if key == ord("q"):
                        break
                    elif key == ord("c"):
                        pipe.safety.request_manual_resume()
                        print("[안내] 재개 요청: 현재 프레임에서 유효한 경로와 위험 해제 여부를 확인합니다.")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[알림] 영상 저장 완료: {cfg.get('SAVE_VIDEO')}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(CONFIG)