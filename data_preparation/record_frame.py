"""
Thu frame @30fps, crop 0.5 phần dưới của ảnh.

Cách dùng:
    - Bắt đầu lượt mới : gõ 'r' rồi nhấn ENTER (có đếm ngược 3..2..1 để kịp qua cửa sổ Unity)
    - Ngắt / Tiếp tục  : gõ 'p' rồi nhấn ENTER
    - Ngưng lượt thu   : nhấn ENTER (hoặc gõ 's' + ENTER)
                         -> hỏi Lưu lượt này không? (y/n)
                         -> nếu y: chọn mode 1 / 2 / 3
    - Thoát chương trình : gõ 'q' rồi nhấn ENTER
"""
import select
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ucr_lib import GetStatus, GetRaw, AVControl, CloseSocket

# ====== CẤU HÌNH ======
FPS = 30
CROP_RATIO = 0.5
JPG_QUALITY = 95
START_DELAY = 3
OUT_DIR = Path("data_raw")
STAGING_DIR = Path("data_raw/_staging")

MODES = {
    "1": "normal_driving",
    "2": "recover_wiggle_driving",
    "3": "new_angle_driving",
}

SEND_CONTROL = False
SPEED = 15.0
ANGLE = 0.0
# ======================


def read_line_nonblocking():
    """Kiểm tra non-blocking xem có dòng nào vừa nhập ở stdin không."""
    rlist, _, _ = select.select([sys.stdin], [], [], 0)
    if not rlist:
        return None
    line = sys.stdin.readline()
    if line == "":
        return "q"
    return line.strip().lower()


def crop_lower_half(img, ratio=0.5):
    if img is None or not isinstance(img, np.ndarray) or img.ndim < 2:
        return None
    h = img.shape[0]
    y0 = int(h * (1.0 - ratio))
    return np.ascontiguousarray(img[y0:, :], dtype=np.uint8)


def next_take_dir(mode_name: str) -> Path:
    target_root = OUT_DIR / mode_name
    target_root.mkdir(parents=True, exist_ok=True)
    existing = []
    for p in target_root.glob("take_*"):
        if p.is_dir() and p.name[5:].isdigit():
            existing.append(int(p.name[5:]))
    idx = max(existing) + 1 if existing else 1
    out = target_root / f"take_{idx:03d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def move_staging_to_mode(staging_dir: Path, mode_key: str, session: str, take_num: int):
    mode_name = MODES[mode_key]
    dest_dir = next_take_dir(mode_name)
    files = sorted(staging_dir.glob("*.jpg"))
    for idx, src_file in enumerate(files):
        dst_name = f"{mode_name}_{session}_t{take_num:03d}_{idx:06d}.jpg"
        shutil.move(str(src_file), str(dest_dir / dst_name))
    shutil.rmtree(staging_dir, ignore_errors=True)
    print(f"Đã lưu {len(files)} frame vào: {dest_dir}", flush=True)


def ask_mode_and_save(staging_dir: Path, session: str, take_num: int):
    print("\nChọn mode để lưu:", flush=True)
    print("  1 : normal_driving", flush=True)
    print("  2 : recover_wiggle_driving", flush=True)
    print("  3 : new_angle_driving", flush=True)
    while True:
        choice = input("Chọn (1/2/3) + ENTER: ").strip().lower()
        if choice in MODES:
            move_staging_to_mode(staging_dir, choice, session, take_num)
            return
        print("Chỉ chọn 1, 2 hoặc 3.", flush=True)


def finalize_take(staging_dir: Path, session: str, take_num: int):
    if staging_dir is None or not staging_dir.exists():
        return
    files = sorted(staging_dir.glob("*.jpg"))
    if not files:
        shutil.rmtree(staging_dir, ignore_errors=True)
        print("Lượt này có 0 frame, bỏ qua.", flush=True)
        return

    print(f"\nĐã dừng lượt #{take_num} ({len(files)} frame).", flush=True)
    while True:
        ans = input("Lưu lượt này? (y/n) + ENTER: ").strip().lower()
        if ans == "y":
            ask_mode_and_save(staging_dir, session, take_num)
            return
        if ans == "n":
            shutil.rmtree(staging_dir, ignore_errors=True)
            print("Đã hủy lượt này.", flush=True)
            return
        print("Chỉ nhập 'y' hoặc 'n'.", flush=True)


def countdown_before_start(take_num: int):
    for i in range(START_DELAY, 0, -1):
        print(f"Bắt đầu lượt #{take_num} sau {i}s... click vào cửa sổ Unity", flush=True)
        time.sleep(1)


def stop_car():
    if SEND_CONTROL:
        try:
            AVControl(0.0, 0.0)
        except Exception:
            pass


def main():
    session = datetime.now().strftime("%Y%m%d_%H%M%S")
    dt = 1.0 / FPS

    # Trạng thái: "IDLE" | "RECORDING" | "PAUSED"
    status = "IDLE"
    take_num = 0
    saved = 0
    staging_dir = None

    print("[UCR 2026] Sẵn sàng.", flush=True)
    print("Gõ 'r' + ENTER để bắt đầu (đếm 3..2..1) | 'p' + ENTER để ngắt/tiếp | ENTER để dừng | 'q' + ENTER để thoát", flush=True)

    try:
        for _ in range(2):
            _ = GetStatus()
            _ = GetRaw()

        next_t = time.perf_counter()

        while True:
            _ = GetStatus()
            raw = GetRaw()
            now = time.perf_counter()

            cmd = read_line_nonblocking()
            if cmd is not None:
                if cmd == "q":
                    print("\nThoát chương trình...", flush=True)
                    break

                elif status == "IDLE":
                    if cmd == "r":
                        take_num += 1
                        countdown_before_start(take_num)

                        saved = 0
                        staging_dir = STAGING_DIR / f"take_{take_num:03d}_{int(time.perf_counter() * 1000)}"
                        staging_dir.mkdir(parents=True, exist_ok=True)
                        status = "RECORDING"
                        next_t = time.perf_counter()
                        print(f"ĐANG GHI lượt #{take_num} — nhấn ENTER để dừng, gõ 'p' + ENTER để ngắt/tiếp.", flush=True)
                    else:
                        print("Gõ 'r' + ENTER để bắt đầu thu, hoặc 'q' + ENTER để thoát.", flush=True)

                elif status in ("RECORDING", "PAUSED"):
                    if cmd == "p":
                        if status == "RECORDING":
                            status = "PAUSED"
                            print(f"[PAUSED] Đã ngắt tại {saved} frame. Gõ 'p' + ENTER để tiếp tục.", flush=True)
                        else:
                            status = "RECORDING"
                            next_t = time.perf_counter()
                            print(f"[RECORDING] Tiếp tục ghi lượt #{take_num}.", flush=True)
                    elif cmd in ("", "s"):
                        finalize_take(staging_dir, session, take_num)
                        staging_dir = None
                        saved = 0
                        status = "IDLE"
                        next_t = time.perf_counter()
                        print("Gõ 'r' + ENTER để ghi lượt mới, hoặc 'q' + ENTER để thoát.", flush=True)
                    else:
                        print("Đang thu: nhấn ENTER để dừng, gõ 'p' + ENTER để ngắt/tiếp.", flush=True)

            if status == "RECORDING" and now >= next_t:
                cropped = crop_lower_half(raw, CROP_RATIO)
                if cropped is not None and staging_dir is not None:
                    out_path = staging_dir / f"{saved:06d}.jpg"
                    cv2.imwrite(str(out_path), cropped, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
                    saved += 1
                next_t += dt
                if next_t < now:
                    next_t = now + dt
            elif now >= next_t:
                next_t = now + dt

            if SEND_CONTROL:
                AVControl(SPEED, ANGLE)

            if now < next_t:
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\nDừng bởi Ctrl+C.", flush=True)
    finally:
        if staging_dir is not None and staging_dir.exists():
            finalize_take(staging_dir, session, take_num)
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
        stop_car()
        CloseSocket()
        print("[UCR 2026] Đã đóng socket và thoát.", flush=True)


if __name__ == "__main__":
    main()