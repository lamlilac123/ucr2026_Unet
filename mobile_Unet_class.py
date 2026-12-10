import time

import cv2
import numpy as np
import onnxruntime as ort


class FastLaneDriver:
    """Giữ làn bằng U-Net ONNX: ảnh -> mask đường -> (speed, angle)."""

    WEIGHT_MODES = ("none", "bottom_up", "top_down")
    LANE_BIAS_PX = 14.0  # (+) lệch phải, (-) lệch trái

    # Diện tích đường trong ROI -> hệ số tốc độ (thấp: cua gắt/ngã rẽ, cao: đường thẳng)
    AREA_XP = [0.68, 0.71, 0.75, 0.80, 0.87]
    AREA_FP = [0.00, 0.20, 0.37, 0.68, 0.75]

    def __init__(
        self,
        onnx_path: str = "model_weights/best_unet_mobilenetv3_320x96.onnx",
        input_width: int = 320,
        input_height: int = 96,
        crop_y: int | None = None,
        roi_top_row: int = 20,
        roi_points: list[tuple[int, int]] | None = None,
        num_threads: int = 4,
        K_speed: float = 1.0,
        K_angle: float = 1.0,
        Kd: float = 0.15,
        max_angle: float = 18.0,
        max_speed: float = 45.0,
        min_speed: float = 10.0,
        steer_gamma: float = 1.3,
        weight_mode: str = "top_down",
        weight_range: tuple[float, float] = (1.0, 5.0),
    ):
        self.max_angle = max_angle
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.K_speed = K_speed
        self.K_angle = K_angle
        self.Kd = Kd
        self.steer_gamma = steer_gamma
        self.weight_range = weight_range

        self.W = input_width
        self.H = input_height
        self.crop_y = crop_y
        self.half_W = input_width / 2.0
        self.roi_top = roi_top_row
        self.roi_h = self.H - self.roi_top

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = True
        opts.enable_mem_pattern = True

        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Normalize ImageNet gộp thành x * alpha + beta (ảnh 0-255)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.alpha = (1.0 / (255.0 * std)).reshape(1, 1, 3)
        self.beta = (-mean / std).reshape(1, 1, 3)
        self.input_buffer = np.empty((1, 3, self.H, self.W), dtype=np.float32)

        self.x_indices = np.arange(self.W, dtype=np.float32)
        self.weight_mode = weight_mode
        self.row_weights = self._build_row_weights(weight_mode)

        if roi_points is None:
            roi_points = [(85, 25), (235, 25), (235, 95), (85, 95)]
        self.roi_polygon = np.array(roi_points, dtype=np.int32)
        self.roi_poly_mask = np.zeros((self.H, self.W), dtype=np.uint8)
        cv2.fillPoly(self.roi_poly_mask, [self.roi_polygon], 1)
        self.max_roi_area = int(np.count_nonzero(self.roi_poly_mask))
        assert self.max_roi_area > 0, "Vùng 4 điểm ROI có diện tích bằng 0!"

        # Trạng thái PD và cache cho debug
        self.last_mask = np.zeros((self.H, self.W), dtype=np.uint8)
        self.last_offset_px = 0.0
        self.last_offset_norm = 0.0
        self.last_d_error = 0.0
        self.last_angle = 0.0
        self.last_area_norm = 0.0
        self.last_valid = False
        self.last_time = time.perf_counter()

        # Warm-up rồi reset trạng thái
        dummy = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        for _ in range(5):
            self.compute_control(dummy)
        self.last_angle = 0.0
        self.last_offset_norm = 0.0
        self.last_d_error = 0.0
        self.last_time = time.perf_counter()

    def _build_row_weights(self, mode: str) -> np.ndarray:
        if mode not in self.WEIGHT_MODES:
            raise ValueError(f"weight_mode phải thuộc {self.WEIGHT_MODES}, nhận được: {mode}")
        w_min, w_max = self.weight_range
        if mode == "none":
            return np.ones(self.roi_h, dtype=np.float32)
        if mode == "bottom_up":
            return np.linspace(w_min, w_max, self.roi_h, dtype=np.float32)
        return np.linspace(w_max, w_min, self.roi_h, dtype=np.float32)

    def _crop_to_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Resize về ngang 320 (giữ tỷ lệ), rồi cắt dải cao 96px (mặc định lấy phần dưới cùng)."""
        h, w = frame_bgr.shape[:2]
        if w != self.W:
            h = max(self.H, int(round(h * (self.W / w))))
            frame_bgr = cv2.resize(frame_bgr, (self.W, h), interpolation=cv2.INTER_LINEAR)

        if h <= self.H:
            return cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

        y1 = (h - self.H) if self.crop_y is None else int(np.clip(self.crop_y, 0, h - self.H))
        return frame_bgr[y1 : y1 + self.H, : self.W]

    def _infer_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(self._crop_to_input(frame_bgr), cv2.COLOR_BGR2RGB)
        norm = rgb.astype(np.float32) * self.alpha + self.beta
        self.input_buffer[0] = norm.transpose(2, 0, 1)

        logits = self.session.run([self.output_name], {self.input_name: self.input_buffer})[0]
        return (logits[0, 1] > logits[0, 0]).astype(np.uint8)

    def _extract_features(self, mask: np.ndarray) -> tuple[float, float, bool]:
        """Trả về (offset_px, area_norm, valid)."""
        roi_area_px = int(np.count_nonzero(mask & self.roi_poly_mask))
        area_norm = min(1.0, roi_area_px / self.max_roi_area)

        band = mask[self.roi_top:, :]
        row_counts = band.sum(axis=1, dtype=np.float32)
        total_road_px = int(row_counts.sum())

        valid_rows = row_counts >= 15
        if not np.any(valid_rows) or total_road_px < 50:
            return 0.0, area_norm, False

        row_x_sums = band @ self.x_indices
        row_centers_x = row_x_sums[valid_rows] / row_counts[valid_rows]
        valid_weights = self.row_weights[valid_rows]

        weighted_center_x = float(np.sum(row_centers_x * valid_weights) / np.sum(valid_weights))
        offset_px = (weighted_center_x - self.half_W) + self.LANE_BIAS_PX
        return offset_px, area_norm, True

    def compute_control(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        now = time.perf_counter()
        dt = max(1e-3, min(now - self.last_time, 0.2))
        self.last_time = now

        mask = self._infer_mask(frame_bgr)
        offset_px, area_norm, valid = self._extract_features(mask)

        if valid:
            raw_offset_norm = float(np.clip(offset_px / self.half_W, -1.0, 1.0))

            # Giới hạn tốc độ thay đổi của offset
            delta = np.clip(raw_offset_norm - self.last_offset_norm, -0.12, 0.12)
            offset_norm = self.last_offset_norm + delta

            p_term = np.sign(offset_norm) * (abs(offset_norm) ** self.steer_gamma)

            raw_d = delta / dt
            d_error = 0.3 * (raw_d * 0.033) + 0.7 * self.last_d_error

            steer_cmd = self.K_angle * p_term + self.Kd * d_error
            angle = float(np.clip(steer_cmd * self.max_angle, -self.max_angle, self.max_angle))

            # Tốc độ theo độ lệch: offset > 8px bắt đầu giảm, 55px về min_speed
            red_len = abs(offset_px)
            brake_ratio = float(np.clip((red_len - 8.0) / (55.0 - 8.0), 0.0, 1.0))
            speed_by_offset = self.max_speed - (self.max_speed - self.min_speed) * (brake_ratio ** 0.7)

            # Tốc độ theo diện tích đường trong ROI
            area_factor = float(np.interp(area_norm, self.AREA_XP, self.AREA_FP))
            speed_by_area = self.min_speed + (self.max_speed - self.min_speed) * area_factor

            raw_speed = min(speed_by_offset, speed_by_area) * min(1.0, self.K_speed)
            speed = float(np.clip(raw_speed, self.min_speed, self.max_speed))

            self.last_offset_norm = offset_norm
            self.last_d_error = d_error
        else:
            angle = self.last_angle * 0.95
            speed = self.min_speed

        self.last_mask = mask
        self.last_offset_px = offset_px
        self.last_area_norm = area_norm
        self.last_valid = valid
        self.last_angle = angle

        return speed, angle

    def render_debug(
        self,
        frame_bgr: np.ndarray,
        send_speed: float = 0.0,
        send_angle: float = 0.0,
        scale: int = 3,
    ) -> np.ndarray:
        vis = self._crop_to_input(frame_bgr).copy()

        mask = self.last_mask
        offset_px = self.last_offset_px
        area_norm = self.last_area_norm
        valid = self.last_valid
        in_roi_road = mask & self.roi_poly_mask

        overlay = vis.copy()
        overlay[mask == 1] = (0, 140, 0)
        overlay[in_roi_road == 1] = (0, 255, 0)
        vis = cv2.addWeighted(vis, 0.55, overlay, 0.45, 0)

        cv2.line(vis, (0, self.roi_top), (self.W - 1, self.roi_top), (255, 0, 255), 1)
        cv2.polylines(vis, [self.roi_polygon], isClosed=True, color=(0, 255, 255), thickness=1)
        for px, py in self.roi_polygon:
            cv2.circle(vis, (int(px), int(py)), 2, (0, 0, 255), -1)

        center_x = int(self.half_W)
        cv2.line(vis, (center_x, 0), (center_x, self.H - 1), (255, 255, 255), 1)

        if valid:
            target_x = int(np.clip(self.half_W + offset_px, 0, self.W - 1))
            y_bar = self.H - 14
            cv2.line(vis, (center_x, y_bar), (target_x, y_bar), (0, 0, 255), 2)
            cv2.circle(vis, (target_x, y_bar), 3, (0, 0, 255), -1)

        steer_x = int(np.clip(self.half_W + (send_angle / max(self.max_angle, 1e-3)) * 80.0, 0, self.W - 1))
        cv2.arrowedLine(vis, (center_x, self.H - 1), (steer_x, self.H - 28), (255, 255, 0), 2, tipLength=0.3)

        vis_large = cv2.resize(vis, (self.W * scale, self.H * scale), interpolation=cv2.INTER_NEAREST)
        status_str = "OK" if valid else "LOST"
        status_color = (0, 255, 0) if valid else (0, 0, 255)

        hud1 = f"[{status_str}] W:{self.weight_mode} | Off:{offset_px:+5.1f}px | Area:{area_norm*100:4.1f}%"
        hud2 = f"Speed: {send_speed:5.1f} | Angle: {send_angle:+5.2f} deg"
        cv2.putText(vis_large, hud1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
        cv2.putText(vis_large, hud2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        return vis_large