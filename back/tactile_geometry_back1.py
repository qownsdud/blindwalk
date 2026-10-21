# tactile_geometry.py

import cv2
import numpy as np


class TactileBEVChainAnalyzer:
    """BEV 노드 체인을 구성하고 PCA 편차로 직진 여부를 판정한다."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.scale = cfg.get("FILTER_DOWNSCALE", 0.15)

        self.cam_height = cfg.get("CAM_HEIGHT_M", 1.2)
        self.pitch_rad = np.radians(cfg.get("CAM_PITCH_DEG", 35.0))
        self.fov_h_rad = np.radians(cfg.get("CAM_FOV_H_DEG", 65.0))

        self.max_link_dist = cfg.get("MAX_LINK_DIST_M", 0.50)
        self.max_lateral_step = cfg.get("MAX_LATERAL_STEP", 0.25)

        self.straight_rms_thresh = cfg.get(
            "STRAIGHT_RMS_THRESHOLD", 0.08
        )
        self.straight_max_dev_thresh = cfg.get(
            "STRAIGHT_MAX_DEVIATION", 0.15
        )
        self.min_straight_nodes = cfg.get(
            "MIN_STRAIGHT_NODES", 4
        )
        self.min_line_span = cfg.get(
            "MIN_STRAIGHT_SPAN_M", 0.30
        )

    def _project_to_bev(
        self, px, py, frame_w, frame_h, roi_top=0.5
    ):
        """ROI 픽셀을 근사 BEV 좌표(X, Y), 단위 m로 변환."""

        if frame_w <= 0 or frame_h <= 0:
            return None

        u_norm = (px - frame_w / 2.0) / (frame_w / 2.0)

        y_full = py + frame_h * roi_top
        v_norm = (
            (y_full - frame_h / 2.0) / (frame_h / 2.0)
        )

        f_norm = 1.0 / np.tan(self.fov_h_rad / 2.0)

        ray_cam = np.array(
            [u_norm, v_norm, f_norm],
            dtype=np.float64,
        )
        ray_cam /= np.linalg.norm(ray_cam) + 1e-12

        cp = np.cos(self.pitch_rad)
        sp = np.sin(self.pitch_rad)

        rotation = np.array([
            [1.0, 0.0, 0.0],
            [0.0, cp, sp],
            [0.0, -sp, cp],
        ])

        ray_world = rotation @ ray_cam

        if ray_world[1] <= 1e-4:
            return None

        t = self.cam_height / ray_world[1]

        x_m = ray_world[0] * t
        y_m = ray_world[2] * t

        return float(x_m), float(y_m)

    def extract_bev_nodes(
        self, mask_small, crop_w, crop_h, n_slices=8
    ):
        """마스크를 가로 슬라이스로 나누어 중심 노드를 추출."""

        if mask_small is None or mask_small.ndim != 2:
            return []

        sh, sw = mask_small.shape

        if sh == 0 or sw == 0:
            return []

        n_slices = max(1, min(int(n_slices), sh))
        slice_h = max(1, sh // n_slices)

        nodes = []

        # ROI 하단에서 상단 방향으로 탐색
        for i in reversed(range(n_slices)):
            y_start = i * slice_h
            y_end = (
                (i + 1) * slice_h
                if i < n_slices - 1
                else sh
            )

            band = mask_small[y_start:y_end, :]

            contours, _ = cv2.findContours(
                band.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for cnt in contours:
                if cv2.contourArea(cnt) < max(
                    1.0, 50.0 * self.scale ** 2
                ):
                    continue

                moments = cv2.moments(cnt)

                if moments["m00"] <= 0:
                    continue

                cx_small = moments["m10"] / moments["m00"]
                cy_small = (
                    moments["m01"] / moments["m00"]
                    + y_start
                )

                px = cx_small / self.scale
                py = cy_small / self.scale

                _, _, bw, _ = cv2.boundingRect(cnt)

                bev = self._project_to_bev(
                    px,
                    py,
                    crop_w,
                    crop_h,
                    roi_top=0.5,
                )

                if bev is None:
                    continue

                nodes.append({
                    "pt_bev": np.asarray(
                        bev, dtype=np.float64
                    ),
                    "pt_img": (float(px), float(py)),
                    "width_px": float(bw / self.scale),
                    "slice_idx": int(i),
                })

        return nodes

    @staticmethod
    def _fit_line_pca(points):
        """PCA 직선 피팅 후 RMS, 최대 편차, 직선 길이를 반환."""

        center = points.mean(axis=0)
        centered = points - center

        covariance = (
            centered.T @ centered / len(points)
        )

        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance
        )

        direction = eigenvectors[
            :, int(np.argmax(eigenvalues))
        ]

        direction /= np.linalg.norm(direction) + 1e-12

        normal = np.array([
            -direction[1],
            direction[0],
        ])

        deviations = np.abs(centered @ normal)

        rms = float(
            np.sqrt(np.mean(deviations ** 2))
        )
        max_dev = float(np.max(deviations))

        projections = centered @ direction
        span = float(
            projections.max() - projections.min()
        )

        return rms, max_dev, span

    def analyze_node_chain(self, nodes):
        """대표 노드 체인의 연결성과 직선 편차로 판정."""

        if len(nodes) < self.min_straight_nodes:
            return (
                False,
                "PERCEPTION_UNCERTAIN (Too few nodes)",
                nodes,
            )

        # 1. 슬라이스별 후보 노드 구성
        groups = {}

        for node in nodes:
            groups.setdefault(
                node["slice_idx"], []
            ).append(node)

        # ROI 하단에서 전방 방향으로 처리
        slice_ids = sorted(
            groups.keys(), reverse=True
        )

        selected = []

        # 2. 대표 노드 선택
        for slice_id in slice_ids:
            candidates = groups[slice_id]

            if not selected:
                chosen = min(
                    candidates,
                    key=lambda n: abs(n["pt_bev"][0]),
                )
            else:
                prev = selected[-1]["pt_bev"]

                valid = []

                for candidate in candidates:
                    delta = (
                        candidate["pt_bev"] - prev
                    )

                    lateral_ok = (
                        abs(delta[0])
                        <= self.max_lateral_step
                    )

                    distance_ok = (
                        np.linalg.norm(delta)
                        <= self.max_link_dist * 2.0
                    )

                    if lateral_ok and distance_ok:
                        valid.append(candidate)

                if not valid:
                    return (
                        True,
                        "NON_STRAIGHT "
                        f"(Disconnected slice {slice_id})",
                        selected,
                    )

                chosen = min(
                    valid,
                    key=lambda n: (
                        abs(
                            n["pt_bev"][0] - prev[0]
                        )
                        + 0.25 * abs(
                            n["pt_bev"][1] - prev[1]
                        )
                    ),
                )

            selected.append(chosen)

        # 3. 충분한 대표 노드가 있는지 확인
        if len(selected) < self.min_straight_nodes:
            return (
                False,
                "PERCEPTION_UNCERTAIN "
                "(Too few connected nodes)",
                selected,
            )

        points = np.asarray(
            [n["pt_bev"] for n in selected],
            dtype=np.float64,
        )

        # 4. 인접 노드 사이의 거리 확인
        distances = np.linalg.norm(
            np.diff(points, axis=0),
            axis=1,
        )

        if (
            len(distances)
            and np.any(
                distances > self.max_link_dist * 2.0
            )
        ):
            return (
                True,
                f"NON_STRAIGHT "
                f"(Gap:{float(distances.max()):.2f}m)",
                selected,
            )

        # 5. PCA 직선 피팅
        rms, max_dev, span = self._fit_line_pca(
            points
        )

        # 6. 최종 직진 판정
        is_straight = (
            rms <= self.straight_rms_thresh
            and max_dev <= self.straight_max_dev_thresh
            and span >= self.min_line_span
        )

        if is_straight:
            return (
                False,
                f"STRAIGHT "
                f"(RMS:{rms:.3f}m, "
                f"Max:{max_dev:.3f}m, "
                f"Span:{span:.2f}m)",
                selected,
            )

        return (
            True,
            f"NON_STRAIGHT "
            f"(RMS:{rms:.3f}m, "
            f"Max:{max_dev:.3f}m, "
            f"Span:{span:.2f}m)",
            selected,
        )
