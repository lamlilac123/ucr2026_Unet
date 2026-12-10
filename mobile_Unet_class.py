import time
import cv2
import numpy as np
import onnxruntime as ort


class FastLaneDriver:
    """
    Pipeline suy luận ONNX:
      - Tự động crop khung hình về (320w, 96h) trước khi infer & render debug.
      - weight_mode: "none" | "bottom_up" | "top_down"
      - render_debug: Zero-overhead inference.
    """

    VALID_WEIGHT_MODES = ("none", "bottom_up", "top_down")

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

        # 1. Cấu hình ONNX Runtime tối ưu CPU
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.intra_op_num_threads = num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.enable_cpu_mem_arena = True
        sess_options.enable_mem_pattern = True

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # 2. Pre-compute hệ số Normalize ImageNet
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.alpha = (1.0 / (255.0 * std)).reshape(1, 1, 3)
        self.beta = (-mean / std).reshape(1, 1, 3)

        # 3. Cấp phát trước buffer đầu vào (1, 3, H, W)
        self.input_buffer = np.empty((1, 3, self.H, self.W), dtype=np.float32)

        # 4. Pre-compute trọng số hàng theo weight_mode
        self.x_indices = np.arange(self.W, dtype=np.float32)
        self.weight_mode = weight_mode
        self.row_weights = self._build_row_weights(weight_mode)

        # 5. Pre-compute đa giác 4 điểm ROI (tính động theo roi_points được truyền vào)
        if roi_points is None:
            roi_points = [(85, 25), (235, 25), (235, 95), (85, 95)]
        self.roi_polygon = np.array(roi_points, dtype=np.int32)
        self.roi_poly_mask = np.zeros((self.H, self.W), dtype=np.uint8)
        cv2.fillPoly(self.roi_poly_mask, [self.roi_polygon], 1)

        self.max_roi_area = int(np.count_nonzero(self.roi_poly_mask))
        assert self.max_roi_area > 0, "Vùng 4 điểm ROI có diện tích bằng 0!"

        # Biến trạng thái PD & cache debug
        self.last_mask = np.zeros((self.H, self.W), dtype=np.uint8)
        self.last_offset_px = 0.0
        self.last_offset_norm = 0.0
        self.last_d_error = 0.0
        self.last_angle = 0.0
        self.last_area_norm = 0.0
        self.last_valid = False
        self.last_time = time.perf_counter()

        # Warm-up 5 lần
        dummy = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        for _ in range(5):
            self.compute_control(dummy)
        # Reset trạng thái sau warm-up
        self.last_angle = 0.0
        self.last_offset_norm = 0.0
        self.last_d_error = 0.0
        self.last_time = time.perf_counter()

    def _build_row_weights(self, mode: str) -> np.ndarray:
        if mode not in self.VALID_WEIGHT_MODES:
            raise ValueError(f"weight_mode phải thuộc {self.VALID_WEIGHT_MODES}, nhận được: {mode}")
        w_min, w_max = self.weight_range
        if mode == "none":
            return np.ones(self.roi_h, dtype=np.float32)
        elif mode == "bottom_up":
            return np.linspace(w_min, w_max, self.roi_h, dtype=np.float32)
        else:  # "top_down"
            return np.linspace(w_max, w_min, self.roi_h, dtype=np.float32)

    def set_weight_mode(self, mode: str):
        """Cho phép đổi chế độ trọng số trực tiếp lúc đang chạy."""
        self.weight_mode = mode
        self.row_weights = self._build_row_weights(mode)

    def _crop_to_input(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Cắt khung hình về đúng (320w, 96h) không làm méo tỷ lệ:
        - Nếu chiều ngang != 320, thu phóng giữ nguyên tỷ lệ về ngang 320 trước.
        - Sau đó cắt dải cao 96px tại vị trí crop_y (mặc định là 96px dưới cùng).
        """
        h, w = frame_bgr.shape[:2]
        if w != self.W:
            new_h = max(self.H, int(round(h * (self.W / w))))
            frame_bgr = cv2.resize(frame_bgr, (self.W, new_h), interpolation=cv2.INTER_LINEAR)
            h = new_h

        if h <= self.H:
            return cv2.resize(frame_bgr, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

        y1 = (h - self.H) if self.crop_y is None else int(np.clip(self.crop_y, 0, h - self.H))
        return frame_bgr[y1 : y1 + self.H, : self.W]

    def _infer_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        cropped = self._crop_to_input(frame_bgr)

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        norm = rgb.astype(np.float32) * self.alpha + self.beta
        self.input_buffer[0] = norm.transpose(2, 0, 1)

        logits = self.session.run([self.output_name], {self.input_name: self.input_buffer})[0]
        return (logits[0, 1] > logits[0, 0]).astype(np.uint8)

    def _extract_features(self, mask: np.ndarray) -> tuple[float, float, bool]:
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
        LANE_BIAS_PX = 14.0  # Dương (+): lệch phải | Âm (-): lệch trái
        offset_px = (weighted_center_x - self.half_W) + LANE_BIAS_PX

        return offset_px, area_norm, True

    def compute_control(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        now = time.perf_counter()
        dt = max(1e-3, min(now - self.last_time, 0.2))
        self.last_time = now

        mask = self._infer_mask(frame_bgr)
        offset_px, area_norm, valid = self._extract_features(mask)

        if valid:
            raw_offset_norm = float(np.clip(offset_px / self.half_W, -1.0, 1.0))

            delta = np.clip(raw_offset_norm - self.last_offset_norm, -0.12, 0.12)
            offset_norm = self.last_offset_norm + delta

            p_term = np.sign(offset_norm) * (abs(offset_norm) ** self.steer_gamma)

            raw_d = delta / dt
            d_error = 0.3 * (raw_d * 0.033) + 0.7 * self.last_d_error

            steer_cmd = self.K_angle * p_term + self.Kd * d_error
            angle = float(np.clip(steer_cmd * self.max_angle, -self.max_angle, self.max_angle))

            # 1. Tốc độ giới hạn theo độ lệch offset (đường đỏ)
            red_len = abs(offset_px)
            red_min = 8.0    # Đường đỏ dài quá 8px là bắt đầu hạ speed_now
            red_max = 55.0   # Ép về min_speed sớm hơn một chút

            brake_ratio = float(np.clip((red_len - red_min) / (red_max - red_min), 0.0, 1.0))
            target_speed_offset = self.max_speed - (self.max_speed - self.min_speed) * (brake_ratio ** 0.7)

            # 2. Tốc độ giới hạn theo diện tích mặt đường trong ROI (area_norm)
            # <= 33%: về min_speed trước khi chạm mốc 30%-25% (ngã rẽ 2 đường)
            # 55%: cua gắt -> giảm mạnh (25% dải tốc độ)
            # 62% - 73%: cua vừa -> giảm nhẹ (65% -> 85% dải tốc độ)
            # >= 82%: đường thẳng -> tối đa (100% dải tốc độ)
            area_xp = [0.68, 0.71, 0.75, 0.80, 0.87]
            area_fp = [0.00, 0.2, 0.37, 0.68, 0.75]
            area_factor = float(np.interp(area_norm, area_xp, area_fp))
            target_speed_area = self.min_speed + (self.max_speed - self.min_speed) * area_factor

            # Lấy mức tốc độ thấp hơn để phòng ngừa cả cua gắt (offset lớn) lẫn ngã rẽ (diện tích tụt)
            raw_speed = min(target_speed_offset, target_speed_area) * min(1.0, self.K_speed)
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

        hud_line1 = f"[{status_str}] W:{self.weight_mode} | Off:{offset_px:+5.1f}px | Area:{area_norm*100:4.1f}%"
        hud_line2 = f"Speed: {send_speed:5.1f} | Angle: {send_angle:+5.2f} deg"

        cv2.putText(vis_large, hud_line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
        cv2.putText(vis_large, hud_line2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        return vis_large