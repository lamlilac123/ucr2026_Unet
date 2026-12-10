import threading
import time
from queue import Queue, Empty
import cv2
import numpy as np

from ucr_lib import GetStatus, GetRaw, AVControl, CloseSocket
from mobile_Unet_class import FastLaneDriver

'''
cua gắt: 55% -> giảm mạnh speed 
lái đường thẳng: trên 80% -> tăng speed lên nhưng ko quá nhanh để phản ứng kịp khi đâm vào chỗ sai
cua vừa: min 62%, trung bình 73% -> giảm nhẹ speed
hướng về góc chia 2 đường: 30%, min 25% -> giảm speed về min trước khi chạm mốc này
'''

EMA_ALPHA = 0.75

MY_ROI_4_POINTS = [
    (130, 0),    # Điểm 1: Trên-Trái
    (190, 0),   # Điểm 2: Trên-Phải
    (190, 95),   # Điểm 3: Dưới-Phải
    (130, 95),    # Điểm 4: Dưới-Trái
]


def main():
    print("[UCR 2026] Starting system...")

    driver = FastLaneDriver(
        onnx_path="model_weights/best_unet_mobilenetv3_320x96.onnx",
        crop_y=None,  # None = lấy 96px dưới cùng (320x96). Đổi số nguyên (vd: 80) nếu lúc train cắt cao hơn
        roi_points=MY_ROI_4_POINTS,
        num_threads=4,
        K_speed=1.25,
        K_angle=1.68,
        Kd=0.0,
        max_angle=17.0,
        max_speed=26.0,
        steer_gamma=1.3,
        weight_mode="top_down",
        roi_top_row=0
    )

    predicted_action_queue = Queue(maxsize=1)
    latest_frame = None
    frame_lock = threading.Lock()

    def inference_thread():
        nonlocal latest_frame
        while True:
            try:
                with frame_lock:
                    frame = latest_frame
                    latest_frame = None

                if frame is None:
                    time.sleep(0.001)
                    continue

                speed_pred, angle_pred = driver.compute_control(frame)

                while not predicted_action_queue.empty():
                    try:
                        predicted_action_queue.get_nowait()
                    except Empty:
                        break
                predicted_action_queue.put((speed_pred, angle_pred))

            except Exception as e:
                print(f"[infer] {e}")
                time.sleep(0.05)

    threading.Thread(target=inference_thread, daemon=True).start()

    speed_now, angle_now = 0.0, 0.0

    try:
        while True:
            raw_image = GetRaw()
            state = GetStatus()
            #print(state)
            if raw_image is None:
                continue

            with frame_lock:
                latest_frame = raw_image

            try:
                speed_pred, angle_pred = predicted_action_queue.get_nowait()
                angle_now = EMA_ALPHA * angle_pred + (1.0 - EMA_ALPHA) * angle_now

                speed_alpha = 0.95 if speed_pred < speed_now else 0.30
                speed_now = speed_alpha * speed_pred + (1.0 - speed_alpha) * speed_now
            except Empty:
                pass

            current_speed = float(state.get("Speed", 0.0)) if isinstance(state, dict) else 0.0

            BRAKE_DUTY = 0.6

            speed_error = current_speed - speed_now
            if speed_error > 1.1 and current_speed > 10.0:
                is_braking_pulse = (time.perf_counter() % 0.1) < (0.1 * BRAKE_DUTY)
                if is_braking_pulse:
                    send_speed = 0.0
                else:
                    send_speed = speed_now
                    send_angle = angle_now
            else:
                send_speed = speed_now
                send_angle = angle_now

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