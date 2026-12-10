import threading
import time
from queue import Queue, Empty

import cv2
import numpy as np

from ucr_lib import GetStatus, GetRaw, AVControl, CloseSocket
from mobile_Unet_class import FastLaneDriver

EMA_ALPHA = 0.75   # làm mượt góc lái
BRAKE_DUTY = 0.6   # tỉ lệ thời gian nhả ga trong mỗi chu kỳ phanh 0.1s

ROI_POINTS = [(130, 0), (190, 0), (190, 95), (130, 95)]


def main():
    print("[UCR 2026] Starting system...")

    driver = FastLaneDriver(
        onnx_path="model_weights/best_unet_mobilenetv3_320x96.onnx",
        roi_points=ROI_POINTS,
        K_speed=1.25,
        K_angle=1.68,
        Kd=0.0,
        max_angle=17.0,
        max_speed=26.0,
        steer_gamma=1.3,
        weight_mode="top_down",
        roi_top_row=0,
    )

    action_queue = Queue(maxsize=1)  # chỉ giữ kết quả mới nhất
    latest_frame = None
    frame_lock = threading.Lock()

    def inference_thread():
        nonlocal latest_frame
        while True:
            try:
                with frame_lock:
                    frame, latest_frame = latest_frame, None

                if frame is None:
                    time.sleep(0.001)
                    continue

                action = driver.compute_control(frame)

                while not action_queue.empty():
                    try:
                        action_queue.get_nowait()
                    except Empty:
                        break
                action_queue.put(action)

            except Exception as e:
                print(f"[infer] {e}")
                time.sleep(0.05)

    threading.Thread(target=inference_thread, daemon=True).start()

    speed_now, angle_now = 0.0, 0.0
    send_angle = 0.0

    try:
        while True:
            raw_image = GetRaw()
            state = GetStatus()
            if raw_image is None:
                continue

            with frame_lock:
                latest_frame = raw_image

            try:
                speed_pred, angle_pred = action_queue.get_nowait()
                angle_now = EMA_ALPHA * angle_pred + (1.0 - EMA_ALPHA) * angle_now

                # Giảm tốc phản ứng nhanh, tăng tốc mượt
                speed_alpha = 0.95 if speed_pred < speed_now else 0.30
                speed_now = speed_alpha * speed_pred + (1.0 - speed_alpha) * speed_now
            except Empty:
                pass

            current_speed = float(state.get("Speed", 0.0)) if isinstance(state, dict) else 0.0

            # Xe đang nhanh hơn mục tiêu -> phanh xung (nhả ga theo chu kỳ)
            braking = (
                current_speed - speed_now > 1.1
                and current_speed > 10.0
                and (time.perf_counter() % 0.1) < (0.1 * BRAKE_DUTY)
            )
            if braking:
                send_speed = 0.0
            else:
                send_speed, send_angle = speed_now, angle_now

            send_speed = float(np.clip(send_speed, 0.0, 90.0))
            send_angle = float(np.clip(send_angle, -25.0, 25.0))
            AVControl(send_speed, send_angle)

            debug_view = driver.render_debug(raw_image, send_speed=send_speed, send_angle=send_angle, scale=3)
            cv2.imshow("UCR 2026 - Front Camera", debug_view)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    except Exception as e:
        print(f"\n[!] Error (Is Unity running?): {e}")

    finally:
        print("\n[UCR 2026] Closing connection...")
        AVControl(0.0, 0.0)
        CloseSocket()
        cv2.destroyAllWindows()
        print("[UCR 2026] Exited.")


if __name__ == "__main__":
    main()