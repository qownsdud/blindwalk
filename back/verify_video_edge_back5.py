# verify_video_edge.py

# 4Hz 감지 / STOP 우선 / CONTINUE 안전 확인 후 해제
# 점자블록 중심점(관절) + 인접 블록 연결선(뼈대) 시각화
# + MiDaS_small(ONNX) 깊이 추정으로 장애물 근접도 복합 판정
# + 지면 투영 거리 1m 이내 장애물은 즉시 STOP
# + 점자블록은 화면 중앙 가로 영역에서만 인식
# + 점자블록 클래스는 장애물에서 제외 (길이므로)
# + 사람 검출 강화 (낮은 임계값, 넓은 복도, 더 먼 CAUTION 거리)
# + STOP 거리 밖 ~ CAUTION 거리 이내 위험물은 CAUTION 안내

import os
import threading
import time
import traceback
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import ultralytics
from ultralytics import YOLO

from tactile_geometry import TactileBEVChainAnalyzer
from depth_estimator import DepthEstimator


def _precision_kwargs(use_fp16):
    if not use_fp16:
        return {}
    try:
        ver = tuple(int(x) for x in ultralytics.__version__.split(".")[:3])
    except (ValueError, AttributeError):
        ver = (0, 0, 0)
    return {"quantize": 16} if ver >= (8, 4, 80) else {"half": True}


CONFIG = {
    "SOURCE": "test_video/test_walking_30fps_7.mp4",
    "CAM_WIDTH": None,
    "CAM_HEIGHT": None,
    "CAM_FPS": None,
    "DEBUG_SHOW": True,
    "PROFILE": True,
    "WARMUP": False,
    "MAX_LAG_SEC": 0.30,

    "TACTILE_WEIGHT_PATH":
        r"runs/segment/runs/segment/tactile_unified_v1/weights/best.pt",

    # "TACTILE_WEIGHT_PATH":
    #     r"runs/segment/runs/segment/youngkwang/yolo11n_tactile_guidetwsi.pt",

    # "OBSTACLE_WEIGHT_PATH": "yolo11n.pt",

    "OBSTACLE_WEIGHT_PATH": "runs/detect/runs/detect/youngkwang/best.pt",

    # "OBSTACLE_WEIGHT_PATH":
    #     r"runs/detect/runs/detect/obstacle_16cls_pretrained_success/weights/best.pt",

    "TACTILE_IMGSZ": (384, 640),
    "OBSTACLE_IMGSZ": (384, 640),   # (320,640)→(384,640): 먼 거리 사람 검출용
    "TACTILE_CONF": 0.25,
    "NEIGHBOR_CONF_RELAX": 0.5,
    "DEBUG_RAW_CONF": 0.05,
    "TACTILE_IOU": 0.80,
    "MASK_SMALL_THRESH": 0.30,
    "OBSTACLE_CONF": 0.50,                          # 기본 임계값
    "OBSTACLE_CONF_BY_CLASS": {"person": 0.25},     # 클래스별 임계값 (사람만 완화)
    "OBSTACLE_EVERY_N": 1,
    "OBSTACLE_CLASSES": None,
    "OBSTACLE_REPORT_ALL": True,
    "SPEAK_ANNOUNCEMENTS": True,

    # 길이므로 장애물/위험물에서 제외할 클래스
    "NON_HAZARD_CLASSES": ("tactile_line", "tactile_dot"),

    # 장애물 근접 정지: 지면 투영 거리가 이 값(m) 이하면 위치와 상관없이 STOP.
    # None 또는 0이면 비활성.
    "OBSTACLE_STOP_DIST_M": 1.0,
    # bbox 하단이 장애물 검출 영역의 아래 경계에 잘린 경우(발이 경계 아래),
    # 실제 거리는 계산값보다 가깝다. 그만큼 여유를 더해 판정한다.
    "OBSTACLE_CLIP_MARGIN_M": 0.30,

    # CAUTION: STOP 거리 밖 ~ 이 거리 이내의 위험물
    "OBSTACLE_CAUTION_DIST_M": 3.0,
    "PERSON_CAUTION_DIST_M": 4.0,
    "PERSON_CORRIDOR": (0.10, 0.90),  # 사람은 블록 밖이라도 넓은 복도 안이면 위험 후보

    # STOP 해제 조건: 프레임 수와 경과 시간 모두 충족
    "RELEASE_CLEAR_FRAMES": 3,
    "STOP_CLEAR_TIMEOUT_SEC": 2.0,

    # 4Hz
    "DETECT_PER_SEC": 4.0,

    "TACTILE_ROI_TOP": 0.60,     # 점자블록을 인식할 화면 상단 세로 비율
    "TACTILE_CENTER_FRAC": 0.40, # 점자블록을 인식할 화면 중앙 가로 비율 (0.55 = 가로 중앙 55%)
    "OBSTACLE_ROI_BOTTOM": 0.85,
    "HSV_H_MIN": 12,
    "HSV_H_MAX": 42,
    "HSV_S_MIN": 22,
    "HSV_V_MIN": 40,
    "YELLOW_AREA_RATIO": 0.20,
    "MAX_INST_AREA_RATIO": 0.40,

    "MIN_CONTOUR_AREA": 400,
    "TURN_ANGLE_THRESHOLD": 40.0,
    "BRANCH_WIDTH_RATIO": 1.55,
    "BRANCH_MIN_EXCESS_PX": 4,
    "IRR_CONFIRM_MIN": 2,
    "IRR_CONFIRM_WINDOW": 3,
    "DISCONNECT_AR_RATIO": 1.00,

    "SPATIAL_GATE_MARGIN": 120,
    "SAME_FRAME_MARGIN": 60,
    "NEIGHBOR_COLOR_RELAX": 0.5,
    "FILTER_DOWNSCALE": 0.15,

    "STRAIGHT_RMS_THRESHOLD": 0.08,
    "STRAIGHT_MAX_DEVIATION": 0.15,
    "MAX_LATERAL_STEP": 0.25,
    "MIN_STRAIGHT_NODES": 4,
    "MIN_STRAIGHT_SPAN_M": 0.70,      # GO에 필요한 최소 전방 가시 거리
    "STRAIGHT_MAX_HEADING_DEG": 20.0, # 진행 방향과 경로 방향의 최대 차이

    # 저신뢰 점자블록(가려짐/모션블러) 처리: 설명되지 않는 노란 블록이
    # 채택된 경로 대비 이 비율을 넘으면 GO 대신 불확실로 처리
    "AMBIG_MIN_CONF": 0.05,
    "AMBIG_YELLOW_MIN": 0.60,
    "AMBIG_AREA_RATIO": 0.50,
    "MAX_LINK_DIST_M": 0.50,
    "MIN_PATH_REACH_RATIO": 0.55,   # 점자블록이 ROI 높이의 이 비율 이상 앞으로 이어져야 직진

    # 카메라 설치 값 (실제 장착 상태에 맞게 조정할 것)
    "CAM_HEIGHT_M": 1.2,
    "CAM_PITCH_DEG": 35.0,
    "CAM_FOV_H_DEG": 65.0,

    # 점자블록 정사각형 분할 + 스켈레톤 시각화
    "DRAW_JOINTS": False,
    "DRAW_BLOCK_CELLS": False,    # 칸 외곽선 표시 (기본: 점과 선만)
    "JOINT_LINK_MODE": "tree",    # "tree": 가지 포함 / "chain": 한 줄 연결
    "JOINT_USE_BEV": True,        # True: 탑뷰(BEV)에서 정사각형 분할
    "BEV_PPM": 100,               # BEV 해상도 (픽셀/미터)
    "BLOCK_SIZE_M": None,         # None=자동 추정, 예: 0.30 (30cm 블록)
    "JOINT_LINK_FACTOR": 1.6,     # 블록 한 변 길이 × 이 값 이하만 연결
    "DRAW_CHAIN_NODES": True,    # 직진 판정용 BEV 체인 노드도 표시

    # Depth (MiDaS_small ONNX)
    "DEPTH_ENABLED": True,
    "DEPTH_WEIGHT_PATH": "depth.onnx",
    "DEPTH_INPUT_SIZE": 256,
    "DEPTH_NEAR_THRESH": 0.65,      # 근접도(0~1) 이상이면 "가까움"
    "DEPTH_CRITICAL_THRESH": 0.85,  # 블록 밖이어도 정면 복도에서 이 이상이면 위험
    "DEPTH_STOP_DIST_M": 2.0,       # 블록 위 장애물: 바닥 투영 거리가 이 이하면 "가까움"
    "DEPTH_CORRIDOR": (0.25, 0.75), # 정면 복도 (프레임 가로 비율)
}


class SpeechAnnouncer:
    def __init__(self, enabled=True):
        import queue

        self.enabled = bool(enabled)
        self.jobs = queue.Queue()
        self.engine = None
        self.thread = None

        if self.enabled:
            self.thread = threading.Thread(
                target=self._worker, daemon=True
            )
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
    # 숫자가 작을수록 우선. 충돌 직전(근접 장애물)이 가장 높다.
    PRIORITY = {
        "OBSTACLE_NEAR": -1,
        "PERCEPTION_UNCERTAIN": 0,
        "OBSTACLE_HAZARD": 10,
        "OBSTACLE_CAUTION": 15,
        "PATH_END": 20,
        "TRAFFIC_CONTROL_UNKNOWN": 20,
        "NON_STRAIGHT": 25,
        "TURN_DECISION": 30,
        "SERVICE_INTERACTION": 40,
        "BULGE_UNCERTAIN": 50,
    }

    def __init__(self, clear_frames=3, clear_timeout_sec=2.0):
        self.clear_frames = max(1, int(clear_frames))
        self.clear_timeout_sec = max(0.0, float(clear_timeout_sec))
        self.reset()

    def reset(self):
        self.state = "CONTINUE"
        self.reason = "CLEAR_PATH"
        self.clear_count = 0
        self.clear_since = None
        self.manual_resume_requested = False
        self.episode = 0
        self._prev_out = None

    def request_manual_resume(self):
        self.manual_resume_requested = True

    def update(self, events, clear_path):
        now = time.monotonic()

        stop_events = [
            e for e in events if e.get("requires_stop", False)
        ]
        chosen = (
            min(
                stop_events,
                key=lambda e: self.PRIORITY.get(e["reason"], 999),
            )
            if stop_events else None
        )

        # STOP은 새 위험 이벤트가 있는 즉시 래치한다.
        if chosen is not None:
            if self.state != "STOP_LATCHED":
                self.episode += 1

            self.state = "STOP_LATCHED"
            self.reason = chosen["reason"]
            self.clear_count = 0
            self.clear_since = None

        elif self.state == "STOP_LATCHED":
            # 안전 경로가 확인된 프레임만 해제 카운트에 포함한다.
            if clear_path:
                if self.clear_since is None:
                    self.clear_since = now

                self.clear_count += 1
                elapsed = now - self.clear_since

                if (
                    self.clear_count >= self.clear_frames
                    and elapsed >= self.clear_timeout_sec
                ):
                    self.state = "CONTINUE"
                    self.reason = "CLEAR_PATH"
                    self.clear_count = 0
                    self.clear_since = None
            else:
                self.clear_count = 0
                self.clear_since = None

        # 수동 재개는 위험을 무시하지 않는다.
        # 위험 이벤트가 없고 안전 경로가 확인된 경우에만
        # 해제 조건을 만족하도록 카운트를 유지한다.
        self.manual_resume_requested = False

        # 출력 동작: STOP 래치 > CAUTION > CONTINUE
        caution_events = [e for e in events if e.get("caution")]
        if self.state == "STOP_LATCHED":
            action, out_reason = "STOP", self.reason
        elif caution_events:
            action, out_reason = "CAUTION", "OBSTACLE_CAUTION"
        else:
            action, out_reason = "CONTINUE", self.reason

        changed = (action, out_reason) != self._prev_out
        self._prev_out = (action, out_reason)

        return {
            "action": action,
            "state": self.state,
            "reason": out_reason,
            "priority": self.PRIORITY.get(out_reason, 999),
            "source_event_ids": [
                e.get("event_id") for e in stop_events
            ],
            "active_events": [e.get("reason") for e in stop_events],
            "changed": changed,
            "episode": self.episode,
        }


class TactilePipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        cuda = torch.cuda.is_available()
        self.device = 0 if cuda else "cpu"

        self.tactile = YOLO(
            cfg["TACTILE_WEIGHT_PATH"], task="segment"
        )
        self.obstacle = YOLO(
            cfg["OBSTACLE_WEIGHT_PATH"]
        )

        # 모델에는 가장 낮은 임계값을 주고, 클래스별 필터는 후처리에서 한다.
        self.obs_conf_min = min(
            [cfg["OBSTACLE_CONF"],
             *cfg.get("OBSTACLE_CONF_BY_CLASS", {}).values()]
        )

        self.prec_t = _precision_kwargs(
            cuda and str(cfg["TACTILE_WEIGHT_PATH"]).endswith(".pt")
        )
        self.prec_o = _precision_kwargs(
            cuda and str(cfg["OBSTACLE_WEIGHT_PATH"]).endswith(".pt")
        )

        self.geo_analyzer = TactileBEVChainAnalyzer(cfg)

        self.depth = None
        if cfg.get("DEPTH_ENABLED"):
            try:
                self.depth = DepthEstimator(
                    cfg["DEPTH_WEIGHT_PATH"],
                    cfg["DEPTH_INPUT_SIZE"],
                    use_gpu=cuda,
                )
                print(f"[DEPTH] providers={self.depth.providers}")
            except Exception as exc:
                print(f"[DEPTH] 로드 실패, 2D 마스크 판정으로 대체: {exc}")
                self.depth = None

        self.lower_yellow = np.array(
            [cfg["HSV_H_MIN"], cfg["HSV_S_MIN"], cfg["HSV_V_MIN"]],
            np.uint8,
        )
        self.upper_yellow = np.array(
            [cfg["HSV_H_MAX"], 255, 255], np.uint8
        )

        scale = cfg["FILTER_DOWNSCALE"]
        m = max(2, int(cfg["SPATIAL_GATE_MARGIN"] * scale))
        self.gate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)
        )
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )

        self.pred_conf = (
            cfg["TACTILE_CONF"] * cfg["NEIGHBOR_CONF_RELAX"]
        )
        if cfg["DEBUG_SHOW"]:
            self.pred_conf = min(
                self.pred_conf, cfg["DEBUG_RAW_CONF"]
            )
        # 저신뢰 블록도 모호성 판단에 쓰므로 항상 낮은 임계값으로 받는다.
        self.pred_conf = min(self.pred_conf, cfg["AMBIG_MIN_CONF"])

        ms = max(1, int(cfg["SAME_FRAME_MARGIN"] * scale))
        self.same_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ms + 1, 2 * ms + 1)
        )

        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []
        self.times = {
            "tactile": 0.0, "obstacle": 0.0,
            "post": 0.0, "n": 0,
        }

        self.irr_hist = deque(
            maxlen=max(1, cfg["IRR_CONFIRM_WINDOW"])
        )
        self.safety = SafetyStateManager(
            cfg.get("RELEASE_CLEAR_FRAMES", 3),
            cfg.get("STOP_CLEAR_TIMEOUT_SEC", 2.0),
        )
        self.speaker = SpeechAnnouncer(
            cfg.get("SPEAK_ANNOUNCEMENTS", False)
        )
        self.last_announcement_key = None
        self.first_done = False

        if cfg["WARMUP"]:
            self._warmup()

    def reset(self):
        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []
        self.irr_hist.clear()
        self.safety.reset()
        self.last_announcement_key = None
        self.times = {
            "tactile": 0.0, "obstacle": 0.0,
            "post": 0.0, "n": 0,
        }

    def _warmup(self):
        c = self.cfg
        dummy = np.zeros(
            (c["TACTILE_IMGSZ"][0], c["TACTILE_IMGSZ"][1], 3),
            np.uint8,
        )
        self.tactile.predict(
            dummy, imgsz=list(c["TACTILE_IMGSZ"]),
            verbose=False, device=self.device, **self.prec_t,
        )
        self.obstacle.predict(
            dummy, imgsz=list(c["OBSTACLE_IMGSZ"]),
            verbose=False, device=self.device, **self.prec_o,
        )
        if self.depth is not None:
            try:
                self.depth.predict(
                    np.zeros((c["TACTILE_IMGSZ"][0],
                              c["TACTILE_IMGSZ"][1], 3), np.uint8)
                )
            except Exception as exc:
                print(f"[DEPTH] 워밍업 실패: {exc}")

    @staticmethod
    def _instances_small(res, orig_hw, small_hw, thresh=0.5):
        if res.masks is None or len(res.masks) == 0:
            return None

        data = res.masks.data
        ih, iw = data.shape[1:]
        h0, w0 = orig_hw
        gain = min(ih / h0, iw / w0)
        nw = int(round(w0 * gain))
        nh = int(round(h0 * gain))
        top = int(round((ih - nh) / 2 - 0.1))
        left = int(round((iw - nw) / 2 - 0.1))

        data = data[:, top:top + nh, left:left + nw]
        data = data.float().unsqueeze(0)
        small = (
            F.interpolate(data, size=small_hw, mode="area")[0] > thresh
        )
        return small.cpu().numpy()

    def _color_gate(self, inst, small_bgr, confs):
        c = self.cfg
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(
            hsv, self.lower_yellow, self.upper_yellow
        ) > 0

        n = inst.shape[0]
        flat = inst.reshape(n, -1)
        areas = flat.sum(1)
        area_ratio = areas / float(flat.shape[1])
        yel_ratio = (
            (flat & yellow.reshape(1, -1)).sum(1)
            / np.maximum(areas, 1)
        )

        keep = np.zeros(n, bool)
        rejected = []

        for i in range(n):
            if areas[i] == 0:
                continue

            tag = f"y{yel_ratio[i]:.2f} c{confs[i]:.2f}"
            if area_ratio[i] > c["MAX_INST_AREA_RATIO"]:
                rejected.append(
                    (i, inst[i], f"BIG {area_ratio[i]:.2f} {tag}", False)
                )
                continue

            low_conf = confs[i] < c["TACTILE_CONF"]
            bad_color = yel_ratio[i] < c["YELLOW_AREA_RATIO"]

            if not (low_conf or bad_color):
                keep[i] = True
            else:
                why = "+".join(
                    t for t, failed in (
                        ("LOWCONF", low_conf), ("COLOR", bad_color)
                    ) if failed
                )
                rejected.append((i, inst[i], f"{why} {tag}", True))

        if keep.any():
            zone = cv2.dilate(
                inst[keep].any(0).astype(np.uint8) * 255,
                self.same_kernel,
            ) > 0

            relax_color = (
                c["YELLOW_AREA_RATIO"] * c["NEIGHBOR_COLOR_RELAX"]
            )
            relax_conf = (
                c["TACTILE_CONF"] * c["NEIGHBOR_CONF_RELAX"]
            )
            still = []

            for idx, mask, why, rescuable in rejected:
                rescue = (
                    rescuable
                    and yel_ratio[idx] >= relax_color
                    and confs[idx] >= relax_conf
                    and (mask & zone).any()
                )
                if rescue:
                    keep[idx] = True
                else:
                    still.append((idx, mask, why, rescuable))
            rejected = still

        # 노란색인데 신뢰도만 낮아 버려진 블록 = 경로가 일부만 보이는 신호
        min_px = c["MIN_CONTOUR_AREA"] * c["FILTER_DOWNSCALE"] ** 2
        amb_px = 0
        for idx, _, _, rescuable in rejected:
            if (
                rescuable
                and yel_ratio[idx] >= c["AMBIG_YELLOW_MIN"]
                and confs[idx] >= c["AMBIG_MIN_CONF"]
                and areas[idx] >= min_px
            ):
                amb_px += int(areas[idx])

        return inst[keep], [
            (mask, why) for _, mask, why, _ in rejected
        ], amb_px

    def _spatial_gate(self, valid, sh, sw, full_h_small):
        c = self.cfg
        scale = c["FILTER_DOWNSCALE"]
        min_area = c["MIN_CONTOUR_AREA"] * scale ** 2
        band_init = 0.25 * full_h_small
        band_enter = 0.18 * full_h_small

        n = len(valid)
        no_prev = (
            self.prev_small is None
            or cv2.countNonZero(self.prev_small) < min_area
        )
        allowed = (
            None if no_prev
            else cv2.dilate(self.prev_small, self.gate_kernel)
        )

        boxes, ok = [], np.zeros(n, bool)

        for i, mask in enumerate(valid):
            rows = np.flatnonzero(mask.any(1))
            cols = np.flatnonzero(mask.any(0))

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
                large = mask.sum() > min_area * 4.0
                ok[i] = connected or from_bottom or large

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

        stable = cv2.morphologyEx(
            raw, cv2.MORPH_CLOSE, self.close_kernel
        )
        return stable, rejected

    def _ground_xz(self, xs, ys, w, h, roi_y):
        """작은 ROI 좌표 -> 지면 좌표 (X 우측, Z 전방) [m]. 실패 시 None."""
        an = self.geo_analyzer
        scale = self.cfg["FILTER_DOWNSCALE"]
        px = np.asarray(xs, np.float64) / scale
        py = np.asarray(ys, np.float64) / scale + roi_y

        u = (px - w / 2.0) / (w / 2.0)
        v = (py - h / 2.0) / (w / 2.0)
        f = 1.0 / np.tan(an.fov_h_rad / 2.0)

        cp, sp = np.cos(an.pitch_rad), np.sin(an.pitch_rad)
        y_w = cp * v + sp * f
        z_w = -sp * v + cp * f

        if np.any(y_w <= 1e-4):
            return None

        t = an.cam_height / y_w
        return u * t, z_w * t

    def _bev_setup(self, sw, sh, w, h, roi_y):
        """작은 ROI 이미지 -> BEV 이미지 호모그래피. (H, (bw, bh), ppm)."""
        c = self.cfg
        fallback = (np.eye(3), (sw, sh), None)

        if not c["JOINT_USE_BEV"]:
            return fallback

        corners = np.array(
            [[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float64
        )
        g = self._ground_xz(corners[:, 0], corners[:, 1], w, h, roi_y)
        if g is None:
            return fallback

        X, Z = g
        ppm = float(c["BEV_PPM"])
        pad = 0.05
        xmin, xmax = X.min() - pad, X.max() + pad
        zmin, zmax = Z.min() - pad, Z.max() + pad
        bw = int(np.ceil((xmax - xmin) * ppm))
        bh = int(np.ceil((zmax - zmin) * ppm))

        if not (8 <= bw <= 2000 and 8 <= bh <= 2000):
            return fallback

        dst = np.stack(
            [(X - xmin) * ppm, (zmax - Z) * ppm], axis=1
        ).astype(np.float32)
        hm = cv2.getPerspectiveTransform(
            corners.astype(np.float32), dst
        )
        return hm, (bw, bh), ppm

    @staticmethod
    def _pack_squares(bev, r_cfg_px=None, max_cells=80):
        """
        마스크 안에 한 변 2r 정사각형 칸의 중심을 가까운 쪽부터 채운다.
        거리변환으로 반지름 r 이상 들어가는 중심선 위 점만 후보로 삼고,
        하나를 고를 때마다 반지름 2r 원을 지워 다음 칸이 한 변만큼 떨어지게 한다.
        """
        dt = cv2.distanceTransform(bev, cv2.DIST_L2, 5)
        if dt.max() < 2.0:
            return [], 0.0

        if r_cfg_px:
            r = float(r_cfg_px)
        else:
            r = float(np.percentile(dt[dt > 0], 90)) / 0.9
        r = max(2.0, min(r, float(dt.max())))

        cand_all = dt >= 0.85 * r
        alive = cand_all.astype(np.uint8)
        bh, bw = alive.shape
        rho = max(1, int(round(2.0 * r)) - 1)
        centers = []

        for _ in range(max_cells):
            ys, xs = np.nonzero(alive)
            if ys.size == 0:
                break

            y = int(ys.max())          # 화면 아래(가까운 쪽)부터
            xs_row = xs[ys == y]
            runs = np.split(
                xs_row, np.flatnonzero(np.diff(xs_row) > 1) + 1
            )
            run = max(runs, key=len)
            xi = int(round((run[0] + run[-1]) / 2.0))

            # 줄 폭의 한가운데로 가로 위치 보정
            lo = xi
            while lo > 0 and cand_all[y, lo - 1]:
                lo -= 1
            hi = xi
            while hi < bw - 1 and cand_all[y, hi + 1]:
                hi += 1
            x = (lo + hi) / 2.0

            centers.append((x, float(y)))
            cv2.circle(alive, (int(round(x)), y), rho, 0, -1)

        return centers, r

    @staticmethod
    def _link_joints(pts, max_d):
        """최소신장트리로 인접 칸을 연결. max_d 보다 먼 간선은 제외."""
        n = len(pts)
        if n < 2:
            return []

        pts = np.asarray(pts, np.float64)
        dist = np.linalg.norm(pts[:, None] - pts[None], axis=2)

        in_tree = np.zeros(n, bool)
        in_tree[0] = True
        best = dist[0].copy()
        parent = np.zeros(n, int)
        edges = []

        for _ in range(n - 1):
            cand = np.where(in_tree, np.inf, best)
            j = int(np.argmin(cand))
            if not np.isfinite(cand[j]):
                break
            if best[j] <= max_d:
                edges.append((int(parent[j]), j))
            in_tree[j] = True
            upd = (dist[j] < best) & ~in_tree
            best = np.where(upd, dist[j], best)
            parent = np.where(upd, j, parent)

        return edges

    @staticmethod
    def _chain_joints(pts, max_d):
        """가장 가까운 점에서 시작해 가장 가까운 점으로 한 줄로 잇는다."""
        n = len(pts)
        if n < 2:
            return []

        pts = np.asarray(pts, np.float64)
        visited = np.zeros(n, bool)
        cur = int(np.argmax(pts[:, 1]))
        visited[cur] = True
        edges = []

        while True:
            d = np.linalg.norm(pts - pts[cur], axis=1)
            d[visited] = np.inf
            j = int(np.argmin(d))
            if not np.isfinite(d[j]) or d[j] > max_d:
                break
            edges.append((cur, j))
            visited[j] = True
            cur = j

        return edges

    def _split_blocks(self, stable, w, h, roi_y):
        """
        점자블록 마스크를 정사각형 칸으로 분할한다.
        반환: joints(중심/모서리, 원본 좌표), bones(칸 사이 연결 인덱스).
        """
        c = self.cfg
        scale = c["FILTER_DOWNSCALE"]
        sh, sw = stable.shape

        hm, (bw, bh), ppm = self._bev_setup(sw, sh, w, h, roi_y)

        if ppm is None:
            bev = stable.copy()
        else:
            bev = cv2.warpPerspective(
                stable, hm, (bw, bh), flags=cv2.INTER_LINEAR
            )
        bev = (bev > 127).astype(np.uint8) * 255

        r_cfg = None
        if c["BLOCK_SIZE_M"] and ppm is not None:
            r_cfg = 0.5 * float(c["BLOCK_SIZE_M"]) * ppm

        centers, r = self._pack_squares(bev, r_cfg)
        if not centers:
            return [], []

        pts = np.array(centers, np.float64)
        n = len(pts)
        max_d = c["JOINT_LINK_FACTOR"] * 2.0 * r
        if c["JOINT_LINK_MODE"] == "chain":
            edges = self._chain_joints(pts, max_d)
        else:
            edges = self._link_joints(pts, max_d)

        # 칸 방향: 이웃 연결선 각도를 90도 주기로 평균
        nbr = [[] for _ in range(n)]
        for a, b in edges:
            nbr[a].append(b)
            nbr[b].append(a)

        theta = np.zeros(n)
        for i in range(n):
            if nbr[i]:
                ang = np.array([
                    np.arctan2(
                        pts[j, 1] - pts[i, 1], pts[j, 0] - pts[i, 0]
                    )
                    for j in nbr[i]
                ])
                theta[i] = np.angle(np.exp(4j * ang).mean()) / 4.0

        local = np.array(
            [[-r, -r], [r, -r], [r, r], [-r, r]], np.float64
        )
        allp = []
        for i in range(n):
            cs, sn = np.cos(theta[i]), np.sin(theta[i])
            rot = np.array([[cs, -sn], [sn, cs]])
            allp.append(pts[i])
            allp.extend(pts[i] + local @ rot.T)

        allp = np.asarray(allp, np.float32).reshape(-1, 1, 2)
        if ppm is not None:
            allp = cv2.perspectiveTransform(allp, np.linalg.inv(hm))

        back = allp.reshape(n, 5, 2).astype(np.float64) / scale
        back[:, :, 1] += roi_y

        joints = []
        for i in range(n):
            quad = back[i, 1:].astype(np.float32)
            area = abs(cv2.contourArea(quad))
            joints.append({
                "pt": (float(back[i, 0, 0]), float(back[i, 0, 1])),
                "corners": quad,
                "size": float(np.sqrt(area)),
            })

        return joints, edges

    @staticmethod
    def _hazard(stable_small, box, roi_y, scale):
        sh, sw = stable_small.shape
        x1, y1, x2, y2 = box

        foot_y1_full = y2 - (y2 - y1) * 0.15
        fx1 = int(x1 * scale)
        fx2 = int(np.ceil(x2 * scale))
        fy1 = int((foot_y1_full - roi_y) * scale)
        fy2 = int(np.ceil((y2 - roi_y) * scale))

        fx1, fx2 = max(0, fx1), min(sw, fx2)
        fy1, fy2 = max(0, fy1), min(sh, fy2)

        if fy2 <= fy1:
            fy1 = max(0, fy2 - 1)
        if fx2 <= fx1 or fy2 <= 0:
            return False

        foot = stable_small[fy1:fy2, fx1:fx2]
        return (
            foot.size > 0
            and cv2.countNonZero(foot) / foot.size > 0.10
        )

    def _ground_dist(self, box, w, h, roi_y):
        """bbox 하단 중앙을 지면에 투영한 카메라-물체 거리[m]. 실패 시 None."""
        scale = self.cfg["FILTER_DOWNSCALE"]
        cx = (box[0] + box[2]) / 2.0
        g = self._ground_xz(
            [cx * scale], [(box[3] - roi_y) * scale], w, h, roi_y
        )
        if g is None:
            return None
        X, Z = g
        return float(np.hypot(X[0], Z[0]))

    def _is_close(self, near, ground_m):
        """True/False, 판단 근거가 없으면 None."""
        c = self.cfg
        if self.depth is None:
            return None
        signals = []
        if near is not None:
            signals.append(near >= c["DEPTH_NEAR_THRESH"])
        if ground_m is not None:
            signals.append(ground_m <= c["DEPTH_STOP_DIST_M"])
        if not signals:
            return None
        return any(signals)

    def process(self, frame):
        c = self.cfg
        h, w = frame.shape[:2]
        scale = c["FILTER_DOWNSCALE"]

        roi_y = int(h * c["TACTILE_ROI_TOP"])
        obs_bottom = int(h * c["OBSTACLE_ROI_BOTTOM"])
        crop = frame[roi_y:]
        obs_crop = frame[:obs_bottom]
        ch = h - roi_y

        sw = max(1, int(w * scale))
        sh = max(1, int(ch * scale))

        # 점자블록 인식 가로 범위 (화면 중앙 TACTILE_CENTER_FRAC)
        center_frac = float(np.clip(c["TACTILE_CENTER_FRAC"], 0.05, 1.0))
        band_lo = int(round(sw * (1.0 - center_frac) / 2.0))
        band_hi = sw - band_lo
        band_x = (
            int(w * (1.0 - center_frac) / 2.0),
            int(w * (1.0 + center_frac) / 2.0),
        )

        # 항상 초기화해 점자블록 미검출 시에도 안전하게 반환한다.
        reason = "PERCEPTION_UNCERTAIN:NO_TACTILE"
        chain_nodes = []
        bev_nodes = []

        t0 = time.perf_counter()

        t_res = self.tactile.predict(
            crop,
            imgsz=list(c["TACTILE_IMGSZ"]),
            conf=self.pred_conf,
            agnostic_nms=True,
            iou=c["TACTILE_IOU"],
            verbose=False,
            device=self.device,
            **self.prec_t,
        )[0]

        t1 = time.perf_counter()

        if self.detect_count % max(1, c["OBSTACLE_EVERY_N"]) == 0:
            o_res = self.obstacle.predict(
                obs_crop,
                imgsz=list(c["OBSTACLE_IMGSZ"]),
                conf=self.obs_conf_min,
                classes=c["OBSTACLE_CLASSES"],
                verbose=False,
                device=self.device,
                **self.prec_o,
            )[0]

            self.last_obstacles = []

            if o_res.boxes is not None and len(o_res.boxes):
                boxes = o_res.boxes.xyxy.cpu().numpy()
                classes = o_res.boxes.cls.cpu().numpy().astype(int)
                confs = o_res.boxes.conf.cpu().numpy()

                # 점자블록 클래스 제외 + 클래스별 신뢰도 필터
                by_cls = c["OBSTACLE_CONF_BY_CLASS"]
                ignore = set(c["NON_HAZARD_CLASSES"])
                keep = []
                for i, (cid, cf) in enumerate(zip(classes, confs)):
                    nm = self.obstacle.names.get(int(cid), "etc")
                    if nm in ignore:
                        continue
                    if cf < by_cls.get(nm, c["OBSTACLE_CONF"]):
                        continue
                    keep.append(i)

                if keep:
                    # 장애물이 있을 때만 깊이 추론 (지연 최소화)
                    depth_map = None
                    if self.depth is not None:
                        try:
                            depth_map = self.depth.predict(frame)
                        except Exception as exc:
                            print(f"[DEPTH] 추론 실패: {exc}")

                    # 16개 핵심 클래스 목록
                    target_16_classes = {
                        "tactile_line", "tactile_dot", "stairs", "curb", "caution_zone",
                        "bollard", "barricade", "pole", "tree_trunk", "bicycle",
                        "movable_signage", "vehicle", "person", "traffic_light",
                        "facility", "overhang"
                    }

                    for i in keep:
                        box, cls_id, conf = boxes[i], classes[i], confs[i]
                        raw_name = self.obstacle.names.get(int(cls_id), "etc")

                        # 16종에 속하면 원래 이름 유지, 그 외에는 "etc"로 통합
                        final_name = (
                            raw_name if raw_name in target_16_classes
                            else "etc"
                        )

                        near = DepthEstimator.box_depth(depth_map, box)
                        self.last_obstacles.append((
                            box,
                            final_name,
                            float(conf),
                            near,
                        ))

        self.detect_count += 1
        t2 = time.perf_counter()

        inst = self._instances_small(
            t_res, (ch, w), (sh, sw), c["MASK_SMALL_THRESH"]
        )

        # 중앙 영역 밖의 점자블록 마스크는 버린다.
        if inst is not None and center_frac < 1.0:
            col_ok = np.zeros(sw, bool)
            col_ok[band_lo:band_hi] = True
            inst = inst & col_ok[None, None, :]

        if inst is not None:
            small_bgr = cv2.resize(
                crop, (sw, sh), interpolation=cv2.INTER_AREA
            )
            confs = t_res.boxes.conf.cpu().numpy()
            valid, rejected_color, amb_px = self._color_gate(
                inst, small_bgr, confs
            )
        else:
            valid = np.zeros((0, sh, sw), bool)
            rejected_color = []
            amb_px = 0

        stable, rejected_spatial = self._spatial_gate(
            valid, sh, sw, h * scale
        )
        self.prev_small = stable

        # 점자블록을 정사각형 칸으로 나누고 중심 스켈레톤 생성
        joints, bones = [], []
        if c["DRAW_JOINTS"] and cv2.countNonZero(stable) > 0:
            joints, bones = self._split_blocks(stable, w, h, roi_y)

        rejected = []
        for mask, why in list(rejected_color) + rejected_spatial:
            rows = np.flatnonzero(mask.any(1))
            cols = np.flatnonzero(mask.any(0))
            if not rows.size or not cols.size:
                continue

            rejected.append({
                "reason": why,
                "bbox": (
                    int(cols[0] / scale),
                    int(rows[0] / scale) + roi_y,
                    int((cols[-1] + 1) / scale),
                    int((rows[-1] + 1) / scale) + roi_y,
                ),
            })

        irregular = []
        straight_regions = []
        has_tactile = cv2.countNonZero(stable) > 0
        region_bbox = None

        ambig_ratio = amb_px / float(max(cv2.countNonZero(stable), 1))
        ambiguous = bool(
            has_tactile and ambig_ratio > c["AMBIG_AREA_RATIO"]
        )

        if has_tactile:
            # BEV 노드 분석은 프레임당 한 번만 수행한다.
            bev_nodes = self.geo_analyzer.extract_bev_nodes(
                stable, w, ch
            )
            is_irr, reason, chain_nodes = (
                self.geo_analyzer.analyze_node_chain(bev_nodes)
            )

            contours, _ = cv2.findContours(
                stable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                all_pts = np.vstack(contours)
                x, y, bw, bh = cv2.boundingRect(all_pts)
                region_bbox = (
                    int(x / scale),
                    int(y / scale) + roi_y,
                    int((x + bw) / scale),
                    int((y + bh) / scale) + roi_y,
                )
            else:
                region_bbox = (0, roi_y, w, h)

            if reason.startswith("STRAIGHT"):
                straight_regions.append({
                    "reason": reason,
                    "bbox": region_bbox,
                })
            elif reason.startswith("PATH_END"):
                irregular.append({
                    "reason": reason,
                    "cat": "PATH_END",
                    "bbox": region_bbox,
                })
            elif reason.startswith("PERCEPTION_UNCERTAIN"):
                irregular.append({
                    "reason": reason,
                    "cat": "PERCEPTION_UNCERTAIN",
                    "bbox": region_bbox,
                })
            else:
                irregular.append({
                    "reason": reason,
                    "cat": "NON_STRAIGHT",
                    "bbox": region_bbox,
                })

        # 지형 확인 이력. 안전 정지는 확인 이력과 분리한다.
        raw_irregular = list(irregular)
        self.irr_hist.append({it["cat"] for it in raw_irregular})

        confirmed = {
            cat
            for cat in {cat for frame_cats in self.irr_hist
                        for cat in frame_cats}
            if sum(
                cat in frame_cats for frame_cats in self.irr_hist
            ) >= c["IRR_CONFIRM_MIN"]
        }

        irregular = [
            item for item in raw_irregular
            if item["cat"] in confirmed
        ]

        # 장애물 판정: 근접 거리 + 블록 점유 + 깊이/지면 거리 복합
        # 위험 등급: STOP / CAUTION / FAR(표시만)
        hazards, obstacles = [], []
        lo_c, hi_c = c["DEPTH_CORRIDOR"]
        p_lo, p_hi = c["PERSON_CORRIDOR"]
        stop_d = float(c.get("OBSTACLE_STOP_DIST_M") or 0.0)
        clip_m = float(c.get("OBSTACLE_CLIP_MARGIN_M", 0.0))
        caution_d = float(c.get("OBSTACLE_CAUTION_DIST_M") or 0.0)
        person_caution_d = float(
            c.get("PERSON_CAUTION_DIST_M") or caution_d
        )

        for box, name, conf, near in self.last_obstacles:
            on_block = self._hazard(stable, box, roi_y, scale)
            # 지면 투영 거리는 깊이 모델 없이도 계산한다.
            ground_m = self._ground_dist(box, w, h, roi_y)
            close = self._is_close(near, ground_m)
            cx = (box[0] + box[2]) / 2.0

            # 1) 근접 정지: 위치와 상관없이 stop_d 이내면 STOP.
            #    bbox 하단이 검출 영역 아래 경계에 잘렸으면 실제 발 위치는
            #    더 가까우므로 clip_m만큼 여유를 둔다.
            clipped = box[3] >= obs_bottom - 2
            limit = stop_d + (clip_m if clipped else 0.0)
            near_stop = bool(
                stop_d > 0
                and ground_m is not None
                and ground_m <= limit
            )

            # 2) 블록 밖이어도 정면 복도에서 깊이가 매우 가까우면 위험.
            critical = (
                near is not None
                and near >= c["DEPTH_CRITICAL_THRESH"]
                and lo_c * w <= cx <= hi_c * w
            )

            # 3) 사람은 블록 밖이라도 넓은 복도 안에서 가까우면 위험 후보.
            is_person = name == "person"
            c_lim = person_caution_d if is_person else caution_d
            person_in_lane = bool(
                is_person
                and p_lo * w <= cx <= p_hi * w
                and ground_m is not None
                and ground_m <= c_lim
            )

            # 4) 블록 위 + (가깝거나 판단 불가) -> 위험. 판단 불가는 안전 우선.
            dangerous = (
                near_stop
                or (on_block and close is not False)
                or critical
                or person_in_lane
            )

            if not dangerous:
                level = None
            elif near_stop or critical or ground_m is None:
                level = "STOP"          # 거리 불명은 안전 우선
            elif (
                (caution_d > 0 and ground_m <= c_lim)
                or (near is not None and near >= c["DEPTH_NEAR_THRESH"])
            ):
                level = "CAUTION"
            else:
                level = "FAR"

            item = {
                "name": name,
                "conf": round(conf, 2),
                "on_block": on_block,
                "hazard": dangerous,
                "level": level,
                "near_stop": near_stop,
                "depth": None if near is None else round(near, 2),
                "dist_m": (
                    None if ground_m is None else round(ground_m, 2)
                ),
                "bbox": (
                    int(box[0]), int(box[1]),
                    int(box[2]), int(box[3]),
                ),
            }

            if dangerous:
                hazards.append(item)
            if on_block or dangerous or c["OBSTACLE_REPORT_ALL"]:
                obstacles.append(item)

        stop_hazards = [hz for hz in hazards if hz["level"] == "STOP"]
        caution_hazards = [hz for hz in hazards if hz["level"] == "CAUTION"]

        events = []

        def add_event(
            event_reason, event_type, source,
            confidence=None, bbox=None, requires_stop=True,
            caution=False,
        ):
            events.append({
                "event_id": (
                    f"{self.detect_count:08d}-{len(events):02d}"
                ),
                "type": event_type,
                "reason": event_reason,
                "source": source,
                "confidence": confidence,
                "bbox": bbox,
                "requires_stop": requires_stop,
                "caution": caution,
            })

        # STOP 판정은 지형 확인용 IRR_CONFIRM_MIN에 종속시키지 않는다.
        # 안전 우선: 미검출/불확실/비직선이면 즉시 STOP 이벤트를 만든다.
        if not has_tactile:
            add_event(
                "PERCEPTION_UNCERTAIN", "NO_TACTILE",
                "tactile_segmentation",
            )
        elif reason.startswith("STRAIGHT") and ambiguous:
            add_event(
                "PERCEPTION_UNCERTAIN", "AMBIGUOUS_TACTILE",
                "tactile_segmentation", bbox=region_bbox,
            )
        elif reason.startswith("STRAIGHT"):
            add_event(
                "STRAIGHT_AHEAD", "STRAIGHT_PATH",
                "tactile_geometry",
                bbox=region_bbox,
                requires_stop=False,
            )
        elif reason.startswith("PATH_END"):
            add_event(
                "PATH_END", "PATH_END_REACH",
                "tactile_geometry", bbox=region_bbox,
            )
        elif reason.startswith("PERCEPTION_UNCERTAIN"):
            add_event(
                "PERCEPTION_UNCERTAIN", "TACTILE_UNCERTAIN",
                "tactile_geometry", bbox=region_bbox,
            )
        else:
            add_event(
                "NON_STRAIGHT", "NON_STRAIGHT_PATH",
                "tactile_geometry", bbox=region_bbox,
            )

        # 기하 분석기가 제공하는 구체적인 후보 사유도 기록한다.
        for item in raw_irregular:
            text_reason = item["reason"]

            if text_reason.startswith("TURN_CANDIDATE"):
                event_reason, event_type = (
                    "TURN_DECISION", "TURN_CANDIDATE"
                )
            elif text_reason.startswith("BULGE_CANDIDATE"):
                event_reason, event_type = (
                    "BULGE_UNCERTAIN", "BULGE_CANDIDATE"
                )
            elif text_reason.startswith("DOT_BLOCK_CANDIDATE"):
                event_reason, event_type = "PATH_END", "DOT_BLOCK"
            else:
                continue

            add_event(
                event_reason, event_type, "tactile_geometry",
                bbox=item["bbox"],
            )

        for hz in hazards:
            if hz["level"] == "STOP":
                add_event(
                    "OBSTACLE_NEAR" if hz["near_stop"]
                    else "OBSTACLE_HAZARD",
                    "OBSTACLE", "yolo_coco",
                    confidence=hz["conf"], bbox=hz["bbox"],
                )
            elif hz["level"] == "CAUTION":
                add_event(
                    "OBSTACLE_CAUTION", "OBSTACLE", "yolo_coco",
                    confidence=hz["conf"], bbox=hz["bbox"],
                    requires_stop=False, caution=True,
                )

        # CAUTION 물체가 남아 있어도 STOP 해제는 가능해야 하므로
        # clear_path에는 STOP 등급 위험물만 반영한다.
        clear_path = bool(
            has_tactile
            and reason.startswith("STRAIGHT")
            and not ambiguous
            and not stop_hazards
            and not raw_irregular
        )

        decision = self.safety.update(events, clear_path)

        # 경로 종료 시 가장 먼 체인 노드 위치(시각화용)
        path_end = None
        if reason.startswith("PATH_END") and chain_nodes:
            far = min(chain_nodes, key=lambda n: n["pt_img"][1])
            path_end = (far["pt_img"][0], far["pt_img"][1] + roi_y)

        object_names = []
        contextual = []

        for ob in obstacles:
            x1, y1, x2, y2 = ob["bbox"]
            cx = (x1 + x2) / 2.0

            if ob["hazard"] or ob["on_block"] or (
                0.20 * w <= cx <= 0.80 * w
                and y2 >= 0.35 * h
            ):
                contextual.append(ob)

        contextual.sort(
            key=lambda ob: (
                not ob["hazard"], not ob["on_block"], -ob["bbox"][3]
            )
        )

        for ob in contextual:
            if ob["name"] not in object_names:
                object_names.append(ob["name"])

        ko_names = {
            "tactile_line": "선형 점자",
            "tactile_dot": "점형 점자",
            "stairs": "계단",
            "curb": "도로 연석",
            "caution_zone": "주의 구역",
            "bollard": "볼라드",
            "barricade": "바리케이드",
            "pole": "기둥",
            "tree_trunk": "가로수",
            "bicycle": "자전거",
            "movable_signage": "이동식 간판",
            "vehicle": "차량",
            "person": "사람",
            "traffic_light": "신호등",
            "facility": "시설물",
            "overhang": "상부 돌출물",
            "etc": "기타 장애물",
        }
        nearby = [ko_names.get(n, "기타 장애물") for n in object_names[:3]]

        reason_text = {
            "OBSTACLE_NEAR":
                f"전방 {stop_d:g}미터 이내에 장애물이 있습니다. "
                "정지하세요.",
            "PERCEPTION_UNCERTAIN":
                "점자블록 경로가 확인되지 않습니다. 정지하세요.",
            "OBSTACLE_HAZARD":
                "진행 경로에 장애물이 감지되었습니다. 정지하세요.",
            "TURN_DECISION":
                "경로 방향 확인이 필요합니다. 정지하세요.",
            "BULGE_UNCERTAIN":
                "점자블록 형상이 불확실합니다. 정지하세요.",
            "PATH_END":
                "정지선 또는 경로 종료 지점입니다. 정지하세요.",
            "TRAFFIC_CONTROL_UNKNOWN":
                "통행 가능 여부를 확인할 수 없습니다. 정지하세요.",
            "SERVICE_INTERACTION":
                "서비스 기기 이용 여부를 확인하세요.",
            "NON_STRAIGHT":
                "직진 경로가 확인되지 않습니다. 정지하세요.",
        }

        announcement = ""

        if decision["action"] == "STOP":
            announcement = reason_text.get(
                decision["reason"],
                "안전 상태를 확인할 수 없습니다. 정지하세요.",
            )

            if nearby:
                announcement += (
                    " 주변에서 " + ", ".join(nearby)
                    + "이(가) 감지되었습니다."
                )

            key = (
                decision["episode"],
                decision["reason"],
                tuple(nearby),
            )

            if key != self.last_announcement_key:
                print(f"[안내] {announcement}")
                self.speaker.say(announcement)
                self.last_announcement_key = key

        elif decision["action"] == "CAUTION":
            cautions = sorted(
                caution_hazards,
                key=lambda hz: (
                    hz["dist_m"] if hz["dist_m"] is not None else 99
                ),
            )[:2]

            parts = []
            for hz in cautions:
                nm = ko_names.get(hz["name"], "기타 장애물")
                if hz["dist_m"] is not None:
                    parts.append(f"전방 {hz['dist_m']:.1f}미터에 {nm}")
                else:
                    parts.append(f"전방에 {nm}")
            announcement = ", ".join(parts) + "이(가) 있습니다. 주의하세요."

            key = ("CAUTION", tuple(hz["name"] for hz in cautions))
            if key != self.last_announcement_key:
                print(f"[안내] {announcement}")
                self.speaker.say(announcement)
                self.last_announcement_key = key

        else:
            self.last_announcement_key = None

        t3 = time.perf_counter()

        if c["PROFILE"] and self.first_done:
            tm = self.times
            tm["tactile"] += t1 - t0
            tm["obstacle"] += t2 - t1
            tm["post"] += t3 - t2
            tm["n"] += 1

            if tm["n"] % 20 == 0:
                n = tm["n"]
                print(
                    f"[PROFILE] tactile {tm['tactile']/n*1000:.1f}ms | "
                    f"obstacle(+depth) {tm['obstacle']/n*1000:.1f}ms | "
                    f"post {tm['post']/n*1000:.1f}ms"
                )

        self.first_done = True

        return {
            "has_tactile": has_tactile,
            "irregular": irregular,
            "hazards": hazards,
            "obstacles": obstacles,
            "rejected": rejected,
            "events": events,
            "decision": decision,
            "announcement": announcement,
            "stable_small": stable,
            "roi_y": roi_y,
            "obs_bottom": obs_bottom,
            "band_x": band_x,
            "geometry_reason": reason,
            "ambig_ratio": ambig_ratio,
            "joints": joints,
            "bones": bones,
            "draw_cells": c["DRAW_BLOCK_CELLS"],
            "path_end": path_end,
            "chain_nodes": [
                (n["pt_img"][0], n["pt_img"][1] + roi_y)
                for n in chain_nodes
            ] if c["DRAW_CHAIN_NODES"] else [],
        }


DISP_H = 540


def draw_joints(vis, res, scale):
    """정사각형 칸, 중심점(관절), 칸 사이 연결선(스켈레톤)을 그린다."""
    joints = res.get("joints", [])

    if joints:
        pts = [
            (int(j["pt"][0] * scale), int(j["pt"][1] * scale))
            for j in joints
        ]

        # 분할된 정사각형 칸
        if res.get("draw_cells", True):
            for j in joints:
                quad = (j["corners"] * scale).astype(np.int32)
                cv2.polylines(
                    vis, [quad.reshape(-1, 1, 2)], True,
                    (255, 200, 0), 1, cv2.LINE_AA,
                )

        # 스켈레톤(칸 중심 연결선)
        for a, b in res.get("bones", []):
            cv2.line(vis, pts[a], pts[b], (0, 0, 0), 4, cv2.LINE_AA)
            cv2.line(
                vis, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA
            )

        # 가장 가까운(화면 아래) 관절은 루트로 강조
        root = max(range(len(pts)), key=lambda i: pts[i][1])

        for i, (p, j) in enumerate(zip(pts, joints)):
            r = max(4, int(j["size"] * scale * 0.12))
            color = (255, 0, 255) if i == root else (0, 255, 0)
            cv2.circle(vis, p, r + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, p, r, color, -1, cv2.LINE_AA)

    # (선택) 직진 판정에 쓰이는 BEV 체인 노드
    for cx, cy in res.get("chain_nodes", []):
        cv2.drawMarker(
            vis, (int(cx * scale), int(cy * scale)),
            (0, 165, 255), cv2.MARKER_DIAMOND, 10, 2,
        )


def draw_debug(frame, res):
    h, w = frame.shape[:2]
    scale = DISP_H / h
    dw = int(w * scale)
    vis = cv2.resize(
        frame, (dw, DISP_H), interpolation=cv2.INTER_LINEAR
    )

    def sc(box):
        return tuple(int(v * scale) for v in box)

    # 점자블록 인식 범위(중앙 영역) 경계선
    # band = res.get("band_x")
    # if band:
    #     y0 = int(res.get("roi_y", 0) * scale)
    #     for bx in band:
    #         x = int(bx * scale)
    #         cv2.line(
    #             vis, (x, y0), (x, DISP_H - 1),
    #             (255, 255, 0), 1, cv2.LINE_AA,
    #         )

    draw_joints(vis, res, scale)

    if res.get("path_end"):
        ex, ey = int(res["path_end"][0] * scale), int(res["path_end"][1] * scale)
        cv2.drawMarker(
            vis, (ex, ey), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 28, 3
        )
        cv2.putText(
            vis, "PATH END", (max(5, ex - 45), max(15, ey - 18)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
        )

    if not res["has_tactile"]:
        cv2.putText(
            vis, "NO TACTILE", (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 140), 1,
        )

    # geometry_reason + 안전 판단(STOP 래치 / CAUTION)으로 GO/CAUTION/STOP 표시
    geometry_reason = res.get("geometry_reason", "")
    go_signal = geometry_reason.startswith("STRAIGHT")
    act = (res.get("decision") or {}).get("action")

    if act == "STOP" or not go_signal:
        signal_text, signal_color = "STOP", (0, 0, 255)
    elif act == "CAUTION":
        signal_text, signal_color = "CAUTION", (0, 215, 255)
    else:
        signal_text, signal_color = "GO", (0, 255, 0)

    # cv2.putText(
    #     vis,
    #     signal_text,
    #     (15, 35),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.9,
    #     signal_color,
    #     2,
    # )

    cv2.putText(
        vis, geometry_reason[:75],
        (15, 48), cv2.FONT_HERSHEY_SIMPLEX,
        0.38, (0, 180, 255), 1,
    )
    cv2.putText(
        vis, f"ambig {res.get('ambig_ratio', 0.0):.2f}",
        (15, 62), cv2.FONT_HERSHEY_SIMPLEX,
        0.38, (0, 180, 255), 1,
    )

    for item in res["rejected"]:
        x1, y1, x2, y2 = sc(item["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(
            vis, "rej " + item["reason"], (x1 + 4, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
        )

    for item in res["irregular"]:
        x1, y1, x2, y2 = sc(item["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis, item["reason"], (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
        )

    for ob in res["obstacles"]:
        x1, y1, x2, y2 = sc(ob["bbox"])

        extra = ""
        if ob.get("depth") is not None:
            extra += f" d{ob['depth']:.2f}"
        if ob.get("dist_m") is not None:
            extra += f" {ob['dist_m']:.1f}m"

        lvl = ob.get("level")
        if lvl == "STOP":
            color = (0, 0, 255)
            tag = "NEAR" if ob.get("near_stop") else "HAZARD"
            label = f"{tag}: {ob['name']} {ob['conf']}{extra}"
        elif lvl == "CAUTION":
            color = (0, 215, 255)
            label = f"CAUTION: {ob['name']} {ob['conf']}{extra}"
        else:
            color = (0, 140, 255)
            label = f"obstacle: {ob['name']} {ob['conf']}{extra}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis, label, (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )

    return vis


def summarize(res):
    decision = res.get("decision")

    if decision:
        extras = [
            e.get("reason", e.get("type", "EVENT"))
            for e in res.get("events", [])
        ]
        msg = f"{decision['action']}:{decision['reason']}"
        if extras:
            msg += " | events=" + ",".join(extras)
        return msg

    parts = []
    if not res["has_tactile"]:
        parts.append("NO_TACTILE")
    parts.extend(i["reason"] for i in res["irregular"])
    parts.extend(
        "HAZARD:" + o["name"] if o["hazard"]
        else "OBSTACLE:" + o["name"]
        for o in res["obstacles"]
    )
    return ", ".join(parts) if parts else "STRAIGHT_OK"


class LatestFrameReader:
    def __init__(self, src, width=None, height=None, fps=None):
        self.cap = (
            cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if os.name == "nt"
            else cv2.VideoCapture(src)
        )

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
        self.thread = threading.Thread(
            target=self._loop, daemon=True
        )

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            with self.lock:
                self.frame = frame
                self.ts = time.perf_counter()
                self.seq += 1

    def latest(self):
        with self.lock:
            return self.frame, self.ts, self.seq

    def wait_first(self, timeout=5.0):
        start = time.perf_counter()
        while self.latest()[0] is None:
            if time.perf_counter() - start > timeout:
                return False
            time.sleep(0.01)
        return True

    def release(self):
        self.stop = True
        self.thread.join(timeout=1.0)
        self.cap.release()


def run_camera(cfg, debug):
    win = "tactile-edge"

    reader = LatestFrameReader(
        cfg["SOURCE"], cfg["CAM_WIDTH"],
        cfg["CAM_HEIGHT"], cfg["CAM_FPS"],
    ).start()

    if not reader.wait_first(5.0):
        print(f"[오류] 카메라 프레임을 받을 수 없습니다: {cfg['SOURCE']}")
        reader.release()
        return

    frame0, _, _ = reader.latest()
    print(
        f"[알림] 카메라 {frame0.shape[1]}x{frame0.shape[0]} | "
        f"{cfg['DETECT_PER_SEC']}Hz 탐지 (q 종료, c 재개 요청)"
    )

    state = {"res": None, "status": "Loading models...", "pipe": None}
    stop = threading.Event()

    def worker():
        interval = 1.0 / max(0.1, cfg["DETECT_PER_SEC"])
        last_seq = -1
        last_msg = None
        lat_sum, lat_n = 0.0, 0

        try:
            load_start = time.perf_counter()
            pipe = TactilePipeline(cfg)
            state["pipe"] = pipe
            state["status"] = "Initializing..."

            print(
                f"[알림] 모델 로드 "
                f"{time.perf_counter() - load_start:.1f}s"
            )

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
                result = pipe.process(frame)
                state["res"] = result

                # 모델 실행 시간이 길어져도 과거 프레임을 몰아서
                # 처리하지 않고 최신 프레임 기준으로 다음 주기를 설정.
                next_t = time.perf_counter() + interval

                if first:
                    first = False
                else:
                    lat_sum += time.perf_counter() - ts
                    lat_n += 1

                    if cfg["PROFILE"] and lat_n % 20 == 0:
                        print(
                            f"[LATENCY] 캡처→결과 평균 "
                            f"{lat_sum / lat_n * 1000:.0f}ms"
                        )

                msg = summarize(result)
                if msg != last_msg:
                    print(f"[{seq:06d}] {msg}")
                    last_msg = msg

        except Exception:
            traceback.print_exc()
            stop.set()

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    try:
        shown = -1

        while not stop.is_set():
            frame, _, seq = reader.latest()

            if not debug or frame is None or seq == shown:
                time.sleep(0.002 if debug else 0.02)
                continue

            shown = seq
            result = state["res"]

            if result:
                vis = draw_debug(frame, result)
            else:
                fh, fw = frame.shape[:2]
                vis = cv2.resize(
                    frame, (int(fw * DISP_H / fh), DISP_H)
                )
                cv2.putText(
                    vis, state["status"], (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2,
                )

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("c") and state["pipe"] is not None:
                state["pipe"].safety.request_manual_resume()
                print("[안내] 재개 요청을 받았습니다.")

    finally:
        stop.set()
        worker_thread.join(timeout=2.0)
        reader.release()
        cv2.destroyAllWindows()


def run(cfg):
    debug = cfg["DEBUG_SHOW"]
    source = cfg["SOURCE"]
    is_cam = isinstance(source, int)

    if is_cam:
        return run_camera(cfg, debug)

    win = "tactile-edge"

    if debug:
        splash = np.zeros((540, 960, 3), np.uint8)
        cv2.putText(
            splash, "Loading models...", (260, 280),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2,
        )
        cv2.imshow(win, splash)
        cv2.waitKey(1)

    load_start = time.perf_counter()
    pipe = TactilePipeline(cfg)
    print(
        f"[알림] 모델 로드 {time.perf_counter() - load_start:.1f}s"
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[오류] 입력을 열 수 없습니다: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0

    detect_hz = max(0.1, cfg["DETECT_PER_SEC"])
    step = fps / detect_hz
    interval = 1.0 / detect_hz
    frame_dt = 1.0 / fps

    print(
        f"[알림] FPS {fps:.1f} | "
        f"파일 평균 {step:.1f}프레임마다 탐지"
    )

    idx = -1
    last_t = 0.0
    last_msg = None
    next_idx = 0.0
    last_res = None
    first_proc = True
    start = time.perf_counter()

    try:
        while True:
            if not cap.grab():
                break

            idx += 1
            now = time.perf_counter()
            due = idx >= next_idx

            if due:
                next_idx += step

            show = debug and (
                (now - start) - idx * frame_dt < cfg["MAX_LAG_SEC"]
            )

            if not (due or show):
                continue

            ok, frame = cap.retrieve()
            if not ok:
                break

            if due:
                last_t = now
                last_res = pipe.process(frame)

                if first_proc:
                    first_proc = False
                    start = time.perf_counter() - idx * frame_dt

                msg = summarize(last_res)
                if msg != last_msg:
                    print(f"[{idx:05d}] {msg}")
                    last_msg = msg

            if show:
                vis = (
                    draw_debug(frame, last_res)
                    if last_res else frame
                )
                cv2.imshow(win, vis)

                ahead = (
                    idx * frame_dt
                    - (time.perf_counter() - start)
                )
                wait = max(1, int(ahead * 1000))
                key = cv2.waitKey(wait) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord("c"):
                    pipe.safety.request_manual_resume()
                    print("[안내] 재개 요청을 받았습니다.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(CONFIG)