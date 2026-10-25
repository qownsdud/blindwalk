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

        # 경로 방향과 진행 방향(카메라 전방)의 허용 차이
        self.max_heading_deg = cfg.get("STRAIGHT_MAX_HEADING_DEG", 20.0)

        # 슬라이스 수 (노드 해상도)
        self.n_slices = cfg.get("BEV_N_SLICES", 8)
        # 같은 슬라이스의 최대 윤곽 면적 대비 이 비율 미만이면 파편으로 제거
        self.node_area_frac = cfg.get("STRAIGHT_NODE_AREA_FRAC", 0.20)
        # 체인 시작점 후보로 검토할 하단 슬라이스 개수
        self.seed_slices = max(1, int(cfg.get("STRAIGHT_SEED_SLICES", 2)))
        # 체인 끝(가장 먼 노드)이 ROI 하단에서 위로 이 비율 이상 뻗어야 한다.
        # 0.55면 ROI 높이의 55% 이상 앞으로 이어져야 직진 경로로 인정.
        self.min_reach_ratio = cfg.get("MIN_PATH_REACH_RATIO", 0.55)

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
        self, mask_small, crop_w, crop_h, n_slices=None
    ):
        """마스크를 가로 슬라이스로 나누어 중심 노드를 추출."""

        if mask_small is None or mask_small.ndim != 2:
            return []

        sh, sw = mask_small.shape

        if sh == 0 or sw == 0:
            return []

        if n_slices is None:
            n_slices = self.n_slices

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

            slice_nodes = []

            for cnt in contours:
                area = float(cv2.contourArea(cnt))

                if area < max(1.0, 50.0 * self.scale ** 2):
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

                slice_nodes.append({
                    "pt_bev": np.asarray(
                        bev, dtype=np.float64
                    ),
                    "pt_img": (float(px), float(py)),
                    "width_px": float(bw / self.scale),
                    "slice_idx": int(i),
                    "area": area,
                    "y_ratio": float(py / crop_h),
                })

            # 같은 슬라이스의 주 영역에 비해 아주 작은 파편은 노드에서 제외.
            # 원근에 따른 크기 차이는 같은 슬라이스 안에서만 비교하므로 영향 없다.
            if slice_nodes:
                a_max = max(n["area"] for n in slice_nodes)
                slice_nodes = [
                    n for n in slice_nodes
                    if n["area"] >= self.node_area_frac * a_max
                ]

            nodes.extend(slice_nodes)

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

        # 전방(Z축)과 직선 방향이 이루는 각. 0도면 정면.
        heading = float(np.degrees(
            np.arctan2(abs(direction[0]), abs(direction[1]))
        ))

        return rms, max_dev, span, heading

    def _grow_chain(self, groups, slice_ids, seed_pos, seed):
        """seed 노드에서 시작해 위쪽 슬라이스로 체인을 확장한다."""

        selected = [seed]
        broken = None

        for slice_id in slice_ids[seed_pos + 1:]:
            candidates = groups[slice_id]
            prev = selected[-1]["pt_bev"]

            valid = []

            for candidate in candidates:
                delta = candidate["pt_bev"] - prev

                lateral_ok = (
                    abs(delta[0]) <= self.max_lateral_step
                )
                distance_ok = (
                    np.linalg.norm(delta)
                    <= self.max_link_dist * 2.0
                )

                if lateral_ok and distance_ok:
                    valid.append(candidate)

            if not valid:
                broken = slice_id
                break

            chosen = min(
                valid,
                key=lambda n: (
                    abs(n["pt_bev"][0] - prev[0])
                    + 0.25 * abs(n["pt_bev"][1] - prev[1])
                ),
            )
            selected.append(chosen)

        return selected, broken

    def _evaluate_chain(self, selected, broken):
        """체인의 직선 적합 결과와 후보 비교용 점수를 계산한다."""

        info = {
            "rms": None, "max_dev": None, "span": None,
            "heading": None, "gap": None, "straight": False,
        }
        n = len(selected)

        if n >= self.min_straight_nodes:
            points = np.asarray(
                [nd["pt_bev"] for nd in selected],
                dtype=np.float64,
            )

            distances = np.linalg.norm(
                np.diff(points, axis=0), axis=1
            )
            gap = (
                float(distances.max())
                if len(distances) else 0.0
            )
            info["gap"] = gap

            rms, max_dev, span, heading = self._fit_line_pca(points)
            info.update(
                rms=rms, max_dev=max_dev, span=span, heading=heading
            )

            info["straight"] = bool(
                broken is None
                and gap <= self.max_link_dist * 2.0
                and rms <= self.straight_rms_thresh
                and max_dev <= self.straight_max_dev_thresh
                and span >= self.min_line_span
                and heading <= self.max_heading_deg
            )

        # 직진 성립 > 끊김 없음 > 체인 길이 > 작은 최대 편차
        score = (
            info["straight"],
            broken is None,
            n,
            -(info["max_dev"] if info["max_dev"] is not None else 0.0),
        )
        return score, info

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

        # 2. 하단 몇 개 슬라이스의 모든 노드를 시작점 후보로 두고
        #    각각 체인을 만든 뒤 가장 좋은 체인을 고른다.
        #    (화면 중앙에 가장 가까운 노드를 시작점으로 고정하면
        #     경로 옆의 파편에 체인이 끌려간다.)
        best = None

        for pos in range(min(self.seed_slices, len(slice_ids))):
            for seed in groups[slice_ids[pos]]:
                selected, broken = self._grow_chain(
                    groups, slice_ids, pos, seed
                )
                score, info = self._evaluate_chain(
                    selected, broken
                )

                if best is None or score > best[0]:
                    best = (score, selected, broken, info)

        _, selected, broken, info = best

        if broken is not None:
            return (
                True,
                f"NON_STRAIGHT (Disconnected slice {broken})",
                selected,
            )

        # 3. 충분한 대표 노드가 있는지 확인
        if len(selected) < self.min_straight_nodes:
            return (
                False,
                "PERCEPTION_UNCERTAIN "
                "(Too few connected nodes)",
                selected,
            )

        # 4. 인접 노드 사이의 거리 확인
        if (
            info["gap"] is not None
            and info["gap"] > self.max_link_dist * 2.0
        ):
            return (
                True,
                f"NON_STRAIGHT (Gap:{info['gap']:.2f}m)",
                selected,
            )

        rms = info["rms"]
        max_dev = info["max_dev"]
        span = info["span"]
        heading = info["heading"]

        # 5. 최종 직진 판정
        if info["straight"]:
            # 직선이어도 앞쪽으로 충분히 이어지지 않으면 경로 종료로 본다.
            # (ROI 하단에 짧은 조각만 있는 경우를 직진으로 오판하지 않기 위함)
            far_ratio = min(nd["y_ratio"] for nd in selected)
            reach = 1.0 - far_ratio

            if reach < self.min_reach_ratio:
                return (
                    True,
                    f"PATH_END "
                    f"(Reach:{reach:.2f}<{self.min_reach_ratio:.2f}, "
                    f"RMS:{rms:.3f}m, Span:{span:.2f}m)",
                    selected,
                )

            return (
                False,
                f"STRAIGHT "
                f"(RMS:{rms:.3f}m, "
                f"Max:{max_dev:.3f}m, "
                f"Span:{span:.2f}m, "
                f"Hdg:{heading:.0f}deg)",
                selected,
            )

        # 직선성은 맞지만 보이는 거리가 짧으면 방향을 확신할 수 없다.
        if (
            rms <= self.straight_rms_thresh
            and max_dev <= self.straight_max_dev_thresh
            and heading <= self.max_heading_deg
            and span < self.min_line_span
        ):
            return (
                False,
                f"PERCEPTION_UNCERTAIN "
                f"(Short lookahead:{span:.2f}m)",
                selected,
            )

        return (
            True,
            f"NON_STRAIGHT "
            f"(RMS:{rms:.3f}m, "
            f"Max:{max_dev:.3f}m, "
            f"Span:{span:.2f}m, "
            f"Hdg:{heading:.0f}deg)",
            selected,
        )