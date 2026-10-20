# verify_video_edge.py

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

# 분리한 기하 분석 모듈 임포트
from tactile_geometry import TactileGeometryAnalyzer


def _precision_kwargs(use_fp16):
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
    "SOURCE": "test_video/test_walking_30fps_5.mp4",
    "CAM_WIDTH": None,
    "CAM_HEIGHT": None,
    "CAM_FPS": None,
    "DEBUG_SHOW": True,
    "PROFILE": True,
    "WARMUP": False,
    "MAX_LAG_SEC": 0.30,
    # --- 모델 ---
    "TACTILE_WEIGHT_PATH": r"runs/segment/runs/segment/tactile_unified_v1/weights/best.pt",
    "OBSTACLE_WEIGHT_PATH": "yolo11n.pt",
    "TACTILE_IMGSZ": (384, 640),
    "OBSTACLE_IMGSZ": (320, 640),
    "TACTILE_CONF": 0.25,
    "NEIGHBOR_CONF_RELAX": 0.5,
    "DEBUG_RAW_CONF": 0.05,
    "TACTILE_IOU": 0.80,
    "MASK_SMALL_THRESH": 0.30,
    "OBSTACLE_CONF": 0.50,
    "OBSTACLE_EVERY_N": 1,
    "OBSTACLE_CLASSES": None,
    "OBSTACLE_REPORT_ALL": True,
    "SPEAK_ANNOUNCEMENTS": True,
    "RELEASE_CLEAR_FRAMES": 3,
    "STOP_CLEAR_TIMEOUT_SEC": 2.0,
    "DETECT_PER_SEC": 4.0,
    # --- ROI / 색상 게이트 ---
    "TACTILE_ROI_TOP": 0.50,
    "OBSTACLE_ROI_BOTTOM": 0.85,
    "HSV_H_MIN": 12,
    "HSV_H_MAX": 42,
    "HSV_S_MIN": 22,
    "HSV_V_MIN": 40,
    "YELLOW_AREA_RATIO": 0.20,
    "MAX_INST_AREA_RATIO": 0.40,
    # --- 기하 판별 계수 ---
    "MIN_CONTOUR_AREA": 400,
    "TURN_ANGLE_THRESHOLD": 20.0,
    "BRANCH_WIDTH_RATIO": 1.55,
    "BRANCH_MIN_EXCESS_PX": 4,
    "IRR_CONFIRM_MIN": 2,
    "IRR_CONFIRM_WINDOW": 3,
    "DISCONNECT_AR_RATIO": 1.00,
    # --- 공간 게이트 ---
    "SPATIAL_GATE_MARGIN": 120,
    "SAME_FRAME_MARGIN": 60,
    "NEIGHBOR_COLOR_RELAX": 0.5,
    "FILTER_DOWNSCALE": 0.15,
}
# =============================================================================


class SpeechAnnouncer:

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
    MANUAL_REASONS = {
        "PERCEPTION_UNCERTAIN",
        "TURN_DECISION",
        "BULGE_UNCERTAIN",
        "PATH_END",
        "TRAFFIC_CONTROL_UNKNOWN",
        "SERVICE_INTERACTION",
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
        chosen = (
            min(stop_events, key=lambda e: self.PRIORITY.get(e["reason"], 0))
            if stop_events
            else None
        )

        if self.manual_resume_requested:
            if chosen is None and clear_path:
                self.state = "CONTINUE"
                self.reason = "CLEAR_PATH"
                self.clear_count = 0
                self.clear_since = None
            self.manual_resume_requested = False

        if chosen is not None:
            self.state = "STOP_LATCHED"
            self.reason = chosen["reason"]
            self.clear_count = 0
            self.clear_since = None
            if previous_state != "STOP_LATCHED":
                self.episode += 1
        elif self.state == "STOP_LATCHED":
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
            "changed": (
                self.state != previous_state or self.reason != previous_reason
            ),
            "episode": self.episode,
        }


class TactilePipeline:

    def __init__(self, cfg):
        self.cfg = cfg
        cuda = torch.cuda.is_available()
        self.device = 0 if cuda else "cpu"

        self.tactile = YOLO(cfg["TACTILE_WEIGHT_PATH"], task="segment")
        self.obstacle = YOLO(cfg["OBSTACLE_WEIGHT_PATH"], task="detect")
        self.prec_t = _precision_kwargs(
            cuda and str(cfg["TACTILE_WEIGHT_PATH"]).endswith(".pt")
        )
        self.prec_o = _precision_kwargs(
            cuda and str(cfg["OBSTACLE_WEIGHT_PATH"]).endswith(".pt")
        )

        # 분리된 기하 분석기 인스턴스 초기화
        self.geo_analyzer = TactileGeometryAnalyzer(cfg)

        self.lower_yellow = np.array(
            [cfg["HSV_H_MIN"], cfg["HSV_S_MIN"], cfg["HSV_V_MIN"]], np.uint8
        )
        self.upper_yellow = np.array([cfg["HSV_H_MAX"], 255, 255], np.uint8)

        scale = cfg["FILTER_DOWNSCALE"]
        m = max(2, int(cfg["SPATIAL_GATE_MARGIN"] * scale))
        self.gate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)
        )
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.pred_conf = cfg["TACTILE_CONF"] * cfg["NEIGHBOR_CONF_RELAX"]
        if cfg["DEBUG_SHOW"]:
            self.pred_conf = min(self.pred_conf, cfg["DEBUG_RAW_CONF"])
        ms = max(1, int(cfg["SAME_FRAME_MARGIN"] * scale))
        self.same_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ms + 1, 2 * ms + 1)
        )

        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []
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
        self.prev_small = None
        self.detect_count = 0
        self.last_obstacles = []
        self.irr_hist.clear()
        self.safety.reset()
        self.last_announcement_key = None
        self.times = {"tactile": 0.0, "obstacle": 0.0, "post": 0.0, "n": 0}

    def _warmup(self):
        c = self.cfg
        dummy = np.zeros(
            (c["TACTILE_IMGSZ"][0], c["TACTILE_IMGSZ"][1], 3), np.uint8
        )
        self.tactile.predict(
            dummy,
            imgsz=list(c["TACTILE_IMGSZ"]),
            verbose=False,
            device=self.device,
            **self.prec_t,
        )
        self.obstacle.predict(
            dummy,
            imgsz=list(c["OBSTACLE_IMGSZ"]),
            verbose=False,
            device=self.device,
            **self.prec_o,
        )

    @staticmethod
    def _instances_small(res, orig_hw, small_hw, thresh=0.5):
        if res.masks is None or len(res.masks) == 0:
            return None
        data = res.masks.data
        ih, iw = data.shape[1:]
        h0, w0 = orig_hw
        gain = min(ih / h0, iw / w0)
        nw, nh = int(round(w0 * gain)), int(round(h0 * gain))
        top = int(round((ih - nh) / 2 - 0.1))
        left = int(round((iw - nw) / 2 - 0.1))
        data = data[:, top : top + nh, left : left + nw].float().unsqueeze(0)
        small = F.interpolate(data, size=small_hw, mode="area")[0] > thresh
        return small.cpu().numpy()

    def _color_gate(self, inst, small_bgr, confs):
        c = self.cfg
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow) > 0
        n = inst.shape[0]
        flat = inst.reshape(n, -1)
        areas = flat.sum(1)
        area_ratio = areas / float(flat.shape[1])
        yel_ratio = (flat & yellow.reshape(1, -1)).sum(1) / np.maximum(areas, 1)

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
                    t
                    for t, f in (("LOWCONF", low_conf), ("COLOR", bad_color))
                    if f
                )
                rejected.append((i, inst[i], f"{why} {tag}", True))

        if keep.any():
            zone = (
                cv2.dilate(
                    inst[keep].any(0).astype(np.uint8) * 255, self.same_kernel
                )
                > 0
            )
            relax_color = c["YELLOW_AREA_RATIO"] * c["NEIGHBOR_COLOR_RELAX"]
            relax_conf = c["TACTILE_CONF"] * c["NEIGHBOR_CONF_RELAX"]
            still = []
            for idx, m, why, rescuable in rejected:
                if (
                    rescuable
                    and yel_ratio[idx] >= relax_color
                    and confs[idx] >= relax_conf
                    and (m & zone).any()
                ):
                    keep[idx] = True
                else:
                    still.append((idx, m, why, rescuable))
            rejected = still
        return inst[keep], [(m, why) for _, m, why, _ in rejected]

    def _spatial_gate(self, valid, sh, sw, full_h_small):
        c = self.cfg
        scale = c["FILTER_DOWNSCALE"]
        min_area = c["MIN_CONTOUR_AREA"] * scale**2
        band_init = 0.25 * full_h_small
        band_enter = 0.18 * full_h_small

        n = len(valid)
        no_prev = (
            self.prev_small is None
            or cv2.countNonZero(self.prev_small) < min_area
        )
        allowed = (
            None if no_prev else cv2.dilate(self.prev_small, self.gate_kernel)
        )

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

    @staticmethod
    def _hazard(stable_small, box, roi_y, scale):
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
        if fx2 <= fx1 or fy2 <= 0:
            return False
        foot = stable_small[fy1:fy2, fx1:fx2]
        return foot.size > 0 and (cv2.countNonZero(foot) / foot.size) > 0.10

    def process(self, frame):
        c = self.cfg
        h, w = frame.shape[:2]
        scale = c["FILTER_DOWNSCALE"]
        roi_y = int(h * c["TACTILE_ROI_TOP"])
        obs_bottom = int(h * c["OBSTACLE_ROI_BOTTOM"])
        crop = frame[roi_y:]
        obs_crop = frame[:obs_bottom]
        ch = h - roi_y
        sw, sh = max(1, int(w * scale)), max(1, int(ch * scale))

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
                conf=c["OBSTACLE_CONF"],
                classes=c["OBSTACLE_CLASSES"],
                verbose=False,
                device=self.device,
                **self.prec_o,
            )[0]
            self.last_obstacles = []
            if o_res.boxes is not None and len(o_res.boxes):
                boxes = o_res.boxes.xyxy.cpu().numpy()
                clss = o_res.boxes.cls.cpu().numpy().astype(int)
                confs = o_res.boxes.conf.cpu().numpy()
                for b, k, cf in zip(boxes, clss, confs):
                    self.last_obstacles.append(
                        (
                            b,
                            self.obstacle.names.get(int(k), "obstacle"),
                            float(cf),
                        )
                    )
        self.detect_count += 1
        t2 = time.perf_counter()

        stable = np.zeros((sh, sw), np.uint8)
        inst = self._instances_small(
            t_res, (ch, w), (sh, sw), c["MASK_SMALL_THRESH"]
        )
        if inst is not None:
            small_bgr = cv2.resize(
                crop, (sw, sh), interpolation=cv2.INTER_AREA
            )
            confs = t_res.boxes.conf.cpu().numpy()
            valid, rej = self._color_gate(inst, small_bgr, confs)
        else:
            valid, rej = np.zeros((0, sh, sw), bool), []
        stable, rej_sp = self._spatial_gate(valid, sh, sw, h * scale)
        self.prev_small = stable
        rejected = []
        for m, why in list(rej) + rej_sp:
            rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
            rejected.append(
                {
                    "reason": why,
                    "bbox": (
                        int(cols[0] / scale),
                        int(rows[0] / scale) + roi_y,
                        int((cols[-1] + 1) / scale),
                        int((rows[-1] + 1) / scale) + roi_y,
                    ),
                }
            )

        irregular, straight_regions, has_tactile = [], [], False
        if cv2.countNonZero(stable) > 0:
            has_tactile = True
            contours, _ = cv2.findContours(
                stable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                # 분리된 기하 분석기 호출
                is_irr, reason = self.geo_analyzer.analyze_contour(cnt)
                if reason == "TOO_SMALL":
                    continue

                x, y, bw, bh = cv2.boundingRect(cnt)
                region_bbox = (
                    int(x / scale),
                    int(y / scale) + roi_y,
                    int((x + bw) / scale),
                    int((y + bh) / scale) + roi_y,
                )
                if is_irr:
                    irregular.append(
                        {
                            "reason": reason,
                            "cat": reason.split()[0],
                            "bbox": region_bbox,
                        }
                    )
                elif reason.startswith("STRAIGHT"):
                    straight_regions.append(
                        {"reason": reason, "bbox": region_bbox}
                    )

        raw_irregular = list(irregular)
        self.irr_hist.append({it["cat"] for it in raw_irregular})
        confirmed = {
            cat
            for cat in self.irr_hist
            if sum(cat in hset for hset in self.irr_hist)
            >= c["IRR_CONFIRM_MIN"]
        }
        irregular = [it for it in raw_irregular if it["cat"] in confirmed]

        hazards, obstacles = [], []
        for box, name, cf in self.last_obstacles:
            on_block = self._hazard(stable, box, roi_y, scale)
            item = {
                "name": name,
                "conf": round(cf, 2),
                "on_block": on_block,
                "bbox": (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
            }
            if on_block:
                hazards.append(item)
            if on_block or c["OBSTACLE_REPORT_ALL"]:
                obstacles.append(item)

        events = []

        def add_event(
            reason,
            event_type,
            source,
            confidence=None,
            bbox=None,
            requires_stop=True,
        ):
            events.append(
                {
                    "event_id": f"{self.detect_count:08d}-{len(events):02d}",
                    "type": event_type,
                    "reason": reason,
                    "source": source,
                    "confidence": confidence,
                    "bbox": bbox,
                    "requires_stop": requires_stop,
                }
            )

        if not has_tactile:
            add_event(
                "PERCEPTION_UNCERTAIN",
                "NO_TACTILE",
                "tactile_segmentation",
                None,
            )
        else:
            if not raw_irregular:
                straight_bbox = None
                if straight_regions:
                    largest_straight = max(
                        straight_regions,
                        key=lambda it: max(
                            0, it["bbox"][2] - it["bbox"][0]
                        )
                        * max(0, it["bbox"][3] - it["bbox"][1]),
                    )
                    straight_bbox = largest_straight["bbox"]
                add_event(
                    "STRAIGHT_AHEAD",
                    "STRAIGHT_PATH",
                    "tactile_geometry",
                    None,
                    straight_bbox,
                    requires_stop=False,
                )

        for it in raw_irregular:
            text_reason = it["reason"]
            if text_reason.startswith("TURN_CANDIDATE"):
                add_event(
                    "TURN_DECISION",
                    "TURN_CANDIDATE",
                    "tactile_geometry",
                    None,
                    it["bbox"],
                )
            elif text_reason.startswith("BULGE_CANDIDATE"):
                add_event(
                    "BULGE_UNCERTAIN",
                    "BULGE_CANDIDATE",
                    "tactile_geometry",
                    None,
                    it["bbox"],
                )
            elif text_reason.startswith("DOT_BLOCK_CANDIDATE"):
                add_event(
                    "PATH_END",
                    "DOT_BLOCK",
                    "tactile_geometry",
                    None,
                    it["bbox"],
                )

        for ob in hazards:
            add_event(
                "OBSTACLE_HAZARD",
                "OBSTACLE",
                "yolo_coco",
                ob["conf"],
                ob["bbox"],
            )

        clear_path = bool(has_tactile and not hazards and not raw_irregular)
        decision = self.safety.update(events, clear_path)

        object_names = []
        contextual = []
        for ob in obstacles:
            x1, y1, x2, y2 = ob["bbox"]
            cx = (x1 + x2) / 2.0
            if ob["on_block"] or (
                0.20 * w <= cx <= 0.80 * w and y2 >= 0.35 * h
            ):
                contextual.append(ob)
        contextual.sort(key=lambda ob: (not ob["on_block"], -ob["bbox"][3]))
        for ob in contextual:
            name = ob["name"]
            if name not in object_names:
                object_names.append(name)
        ko_names = {
            "person": "사람",
            "bicycle": "자전거",
            "car": "자동차",
            "motorcycle": "오토바이",
            "traffic light": "신호등",
            "stop sign": "정지 표지판",
            "bench": "벤치",
        }
        nearby = [ko_names.get(n, n) for n in object_names[:3]]
        reason_text = {
            "PERCEPTION_UNCERTAIN": (
                "점자블록 경로가 확인되지 않습니다. 정지하세요."
            ),
            "OBSTACLE_HAZARD": (
                "진행 경로에 장애물이 감지되었습니다. 정지하세요."
            ),
            "TURN_DECISION": "경로 방향 확인이 필요합니다. 정지하세요.",
            "BULGE_UNCERTAIN": "점자블록 형상이 불확실합니다. 정지하세요.",
            "PATH_END": "정지선 또는 경로 종료 지점입니다. 정지하세요.",
            "TRAFFIC_CONTROL_UNKNOWN": (
                "통행 가능 여부를 확인할 수 없습니다. 정지하세요."
            ),
            "SERVICE_INTERACTION": "서비스 기기 이용 여부를 확인하세요.",
        }
        announcement = ""
        if decision["action"] == "STOP":
            announcement = reason_text.get(
                decision["reason"], "안전 상태를 확인할 수 없습니다. 정지하세요."
            )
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
                    f"obstacle {tm['obstacle']/n*1000:.1f}ms | post"
                    f" {tm['post']/n*1000:.1f}ms"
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
        }


DISP_H = 540


def _prepare_layer(frame_shape, res):
    h, w = frame_shape[:2]
    s = DISP_H / h
    dw = int(w * s)
    roi_s = int(res["roi_y"] * s)
    layer = np.zeros((DISP_H, dw, 3), np.uint8)
    if res["has_tactile"]:
        m = cv2.resize(
            res["stable_small"],
            (dw, DISP_H - roi_s),
            interpolation=cv2.INTER_NEAREST,
        )
        layer[roi_s:][m > 0] = (0, 255, 255)
    res["_layer"], res["_s"], res["_dw"] = layer, s, dw


def draw_debug(frame, res):
    if "_layer" not in res:
        _prepare_layer(frame.shape, res)
    s, dw = res["_s"], res["_dw"]
    vis = cv2.resize(frame, (dw, DISP_H), interpolation=cv2.INTER_LINEAR)
    vis = cv2.addWeighted(vis, 1.0, res["_layer"], 0.4, 0)

    def sc(b):
        return int(b[0] * s), int(b[1] * s), int(b[2] * s), int(b[3] * s)

    if not res["has_tactile"]:
        cv2.putText(
            vis,
            "NO TACTILE",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (140, 140, 140),
            1,
        )
    decision = res.get("decision", {"action": "UNKNOWN", "reason": "NO_DECISION"})
    status_color = (
        (0, 0, 255) if decision.get("action") == "STOP" else (0, 200, 0)
    )
    cv2.putText(
        vis,
        f"{decision.get('action')} | {decision.get('reason')}",
        (15, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        status_color,
        1,
    )

    for rj in res["rejected"]:
        x1, y1, x2, y2 = sc(rj["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (160, 160, 160), 1)
        cv2.putText(
            vis,
            "rej " + rj["reason"],
            (x1 + 4, y1 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
    for it in res["irregular"]:
        x1, y1, x2, y2 = sc(it["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            it["reason"],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    for ob in res["obstacles"]:
        x1, y1, x2, y2 = sc(ob["bbox"])
        if ob["on_block"]:
            color, label = (0, 0, 255), f"HAZARD: {ob['name']} {ob['conf']}"
        else:
            color, label = (0, 140, 255), f"obstacle: {ob['name']} {ob['conf']}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )
    return vis


def summarize(res):
    decision = res.get("decision")
    if decision:
        extras = [
            e.get("reason", e.get("type", "EVENT"))
            for e in res.get("events", [])
        ]
        if extras:
            return (
                f"{decision['action']}:{decision['reason']} |"
                f" events={','.join(extras)}"
            )
        return f"{decision['action']}:{decision['reason']}"
    parts = []
    if not res["has_tactile"]:
        parts.append("NO_TACTILE")
    parts += [i["reason"] for i in res["irregular"]]
    parts += [
        (
            f"HAZARD:{o['name']}"
            if o["on_block"]
            else f"OBSTACLE:{o['name']}"
        )
        for o in res["obstacles"]
    ]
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
                self.frame, self.ts, self.seq = (
                    f,
                    time.perf_counter(),
                    self.seq + 1,
                )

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
    win = "tactile-edge"
    reader = LatestFrameReader(
        cfg["SOURCE"], cfg["CAM_WIDTH"], cfg["CAM_HEIGHT"], cfg["CAM_FPS"]
    ).start()
    if not reader.wait_first(5.0):
        print(f"[오류] 카메라 프레임을 받을 수 없습니다: {cfg['SOURCE']}")
        reader.release()
        return

    f0, _, _ = reader.latest()
    print(
        f"[알림] 카메라 {f0.shape[1]}x{f0.shape[0]} | 실시간"
        f" {cfg['DETECT_PER_SEC']}Hz 탐지 (q 종료, c 재개 요청)"
    )

    state = {"res": None, "status": "Loading models...", "pipe": None}
    stop = threading.Event()

    def worker():
        interval = 1.0 / cfg["DETECT_PER_SEC"]
        next_t, last_seq, last_msg = time.perf_counter(), -1, None
        lat_sum, lat_n = 0.0, 0
        try:
            t_load = time.perf_counter()
            pipe = TactilePipeline(cfg)
            state["pipe"] = pipe
            state["status"] = "Initializing..."
            print(
                f"[알림] 모델 로드 {time.perf_counter() - t_load:.1f}s (카메라는 이미"
                " 동작 중)"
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
                res = pipe.process(frame)
                state["res"] = res
                next_t = now + interval

                if first:
                    first = False
                else:
                    lat_sum += time.perf_counter() - ts
                    lat_n += 1
                    if cfg["PROFILE"] and lat_n % 20 == 0:
                        print(
                            "[LATENCY] 캡처→결과 평균"
                            f" {lat_sum / lat_n * 1000:.0f}ms"
                        )
                msg = summarize(res)
                if msg != last_msg:
                    print(f"[{seq:06d}] {msg}")
                    last_msg = msg
        except Exception:
            traceback.print_exc()
            stop.set()

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        shown = -1
        while not stop.is_set():
            frame, _, seq = reader.latest()
            if not debug or frame is None or seq == shown:
                time.sleep(0.002 if debug else 0.02)
                continue
            shown = seq
            res = state["res"]
            if res:
                vis = draw_debug(frame, res)
            else:
                fh, fw = frame.shape[:2]
                vis = cv2.resize(frame, (int(fw * DISP_H / fh), DISP_H))
                cv2.putText(
                    vis,
                    state["status"],
                    (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 255),
                    2,
                )
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c") and state.get("pipe") is not None:
                state["pipe"].safety.request_manual_resume()
                print(
                    "[안내] 재개 요청: 현재 프레임에서 유효한 경로와 위험 해제 여부를"
                    " 확인합니다."
                )
    finally:
        stop.set()
        th.join(timeout=2.0)
        reader.release()
        cv2.destroyAllWindows()


def run(cfg):
    debug = cfg["DEBUG_SHOW"]
    win = "tactile-edge"
    source = cfg["SOURCE"]
    is_cam = isinstance(source, int)
    if is_cam:
        return run_camera(cfg, debug)
    if debug:
        splash = np.zeros((540, 960, 3), np.uint8)
        cv2.putText(
            splash,
            "Loading models...",
            (260, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win, splash)
        cv2.waitKey(1)

    t_load = time.perf_counter()
    pipe = TactilePipeline(cfg)
    print(f"[알림] 모델 로드 {time.perf_counter() - t_load:.1f}s")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[오류] 입력을 열 수 없습니다: {source}")
        return
    if is_cam:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0
    step = fps / cfg["DETECT_PER_SEC"]
    interval = 1.0 / cfg["DETECT_PER_SEC"]
    frame_dt = 1.0 / fps
    print(
        f"[알림] FPS {fps:.1f} |"
        f" {'카메라(시간 기준)' if is_cam else f'파일(평균 {step:.1f}프레임마다 탐지)'}"
    )

    idx, last_t, last_msg, next_idx = -1, 0.0, None, 0.0
    last_res = None
    first_proc = True
    start = time.perf_counter()
    while True:
        if not cap.grab():
            break
        idx += 1
        now = time.perf_counter()

        if is_cam:
            due = now - last_t >= interval
        else:
            due = idx >= next_idx
            if due:
                next_idx += step

        show = False
        if debug:
            show = (
                True
                if is_cam
                else ((now - start) - idx * frame_dt) < cfg["MAX_LAG_SEC"]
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
            cv2.imshow(win, draw_debug(frame, last_res) if last_res else frame)
            if is_cam:
                wait = 1
            else:
                ahead = idx * frame_dt - (time.perf_counter() - start)
                wait = max(1, int(ahead * 1000))
            key = cv2.waitKey(wait) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                pipe.safety.request_manual_resume()
                print(
                    "[안내] 재개 요청: 현재 프레임에서 유효한 경로와 위험 해제 여부를"
                    " 확인합니다."
                )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run(CONFIG)