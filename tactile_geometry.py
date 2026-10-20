# tactile_geometry.py

import cv2
import numpy as np


class TactileGeometryAnalyzer:
    """점자블록 마스크(컨투어)를 분석하여 선형(직진) 여부, 점형 블록(정지/주의),
    굴절(TURN), 돌출 및 분기(BULGE), 단절(DISCONNECT)을 판정하는 분석기."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.scale = cfg.get("FILTER_DOWNSCALE", 0.15)
        self.min_area = cfg.get("MIN_CONTOUR_AREA", 400) * (self.scale**2)
        self.turn_thresh = cfg.get("TURN_ANGLE_THRESHOLD", 20.0)
        self.branch_width_ratio = cfg.get("BRANCH_WIDTH_RATIO", 1.55)
        self.branch_min_excess_px = cfg.get("BRANCH_MIN_EXCESS_PX", 4)
        self.disconnect_ar = cfg.get("DISCONNECT_AR_RATIO", 1.00)

    @staticmethod
    def _bulge(ys, ws, floor):
        """폭(ws)을 세로 위치(ys)의 1차식(원근 선형 추세)으로 근사하여 
        정상 추세를 벗어난 이상 돌출(초과 비 및 픽셀)을 계산."""
        if len(ws) < 4:
            return 1.0, 0.0
        ys, ws = np.asarray(ys), np.asarray(ws)
        pred = np.polyval(np.polyfit(ys, ws, 1), ys)
        k = int(np.argmax(ws - pred))
        m = np.ones(len(ws), bool)
        m[k] = False
        pred_k = max(
            float(np.polyval(np.polyfit(ys[m], ws[m], 1), ys[k])), floor
        )
        return float(ws[k] / pred_k), float(ws[k] - pred_k)

    def analyze_contour(self, cnt):
        """단일 컨투어(블록 덩어리)를 입력받아 이상 유무 및 상태 반환.
        반환값: (is_irregular: bool, reason_str: str)"""
        area = cv2.contourArea(cnt)
        if area < self.min_area:
            return False, "TOO_SMALL"

        x, y, bw, bh = cv2.boundingRect(cnt)
        local = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(local, [cnt - [x, y]], 255)

        # 1. 점형 블록(Dot Block) 또는 정지선/단절 검사
        # 선형 유도 블록은 진행 방향으로 길쭉하지만(종횡비 > 1.2),
        # 점형 블록은 정사각형에 가깝거나 가로로 넓음 (종횡비 1.0 내외)
        aspect_ratio = float(bh) / max(1.0, float(bw))
        extent = area / float(bw * bh)  # Bounding Box 대비 실제 점유 면적

        if aspect_ratio <= self.disconnect_ar and extent > 0.65:
            # 방향 유도선이 아닌 정지/분기점/단절 구역에 배치된 점형 블록의 전형적 특징
            return True, f"DOT_BLOCK_CANDIDATE (AR:{aspect_ratio:.2f})"

        # 2. 중심선 궤적 분석 (진행 방향 꺾임 검사)
        n_slices = 6
        slice_h = bh // n_slices
        centers, widths = [], []
        if slice_h >= max(2, int(round(6 * self.scale))):
            for i in range(n_slices):
                a = i * slice_h
                b = (i + 1) * slice_h if i < n_slices - 1 else bh
                xs = np.nonzero(local[a:b])[1]
                if xs.size:
                    centers.append((float(xs.mean()) + x, (a + b) / 2.0 + y))
                    widths.append(float(xs.max() - xs.min()))

        min_norm = max(1.0, 5.0 * self.scale)
        max_bend = 0.0
        for i in range(len(centers) - 2):
            v1 = np.subtract(centers[i + 1], centers[i])
            v2 = np.subtract(centers[i + 2], centers[i + 1])
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 < min_norm or n2 < min_norm:
                continue
            cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
            max_bend = max(max_bend, float(np.degrees(np.arccos(cos))))

        if max_bend >= self.turn_thresh:
            return True, f"TURN_CANDIDATE ({max_bend:.0f} deg)"

        # 3. 돌출 및 분기점(Branch / Bulge) 분석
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
            ratio, excess = self._bulge(
                w_ys, w_ws, floor=max(3.0, 10.0 * self.scale)
            )
            if (
                ratio > self.branch_width_ratio
                and excess >= self.branch_min_excess_px
            ):
                return True, f"BULGE_CANDIDATE ({ratio:.2f}x, +{excess:.1f}px)"

        return False, f"STRAIGHT ({max_bend:.0f} deg)"