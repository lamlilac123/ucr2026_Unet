"""
Gom ảnh từ các thư mục chế độ đã thu (mặc định chỉ lấy mode 1 và 2:
normal_driving, recover_wiggle_driving), lấy xen kẽ đều theo thời gian
sao cho tổng số ảnh <= 250 ảnh -> dataset/images/000001.jpg ... + manifest.csv.

Chạy:
    python3 merge_dataset.py
    python3 merge_dataset.py --max-total 250
    python3 merge_dataset.py --modes normal_driving recover_wiggle_driving --max-total 250
    python3 merge_dataset.py --shuffle --seed 42
"""
import argparse
import csv
import os
import random
import shutil
from itertools import zip_longest
from pathlib import Path

DEFAULT_MODES = ["normal_driving", "recover_wiggle_driving"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def load_meta(folder: Path) -> dict:
    """Đọc meta.csv nếu có -> dict {tên_file: row}."""
    meta = {}
    path = folder / "meta.csv"
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "file" in row:
                    meta[row["file"]] = row
    return meta


def collect_mode_items(src_root: Path, mode: str) -> list[tuple[Path, str, dict]]:
    """Thu thập toàn bộ ảnh trong data_raw/<mode> (hỗ trợ cả take_xxx/ lẫn nằm thẳng ở root)."""
    folder = src_root / mode
    if not folder.is_dir():
        return []

    meta = load_meta(folder)
    img_paths = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    return [(p, mode, meta.get(p.name, {})) for p in img_paths]


def uniform_subsample(items: list, k: int) -> list:
    """Lấy k phần tử rải đều (xen kẽ cách quãng) từ danh sách đã sắp xếp."""
    n = len(items)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    # Chọn chỉ số rải đều từ đầu đến cuối chuỗi frame
    indices = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    return [items[idx] for idx in indices]


def allocate_quotas(counts: dict[str, int], max_total: int) -> dict[str, int]:
    """
    Chia đều hạn mức max_total cho các thư mục có ảnh.
    Nếu thư mục nào ít ảnh hơn phần chia đều, phần dư được san đều cho thư mục còn lại.
    """
    quotas = {m: 0 for m in counts}
    remaining = max_total
    active = [m for m, c in counts.items() if c > 0]

    while active and remaining > 0:
        share = max(1, remaining // len(active))
        next_active = []
        used_in_round = 0

        for m in active:
            if remaining <= 0:
                break
            cap = counts[m] - quotas[m]
            take = min(cap, share, remaining)
            quotas[m] += take
            remaining -= take
            used_in_round += take
            if quotas[m] < counts[m]:
                next_active.append(m)

        if used_in_round == 0:
            break
        active = next_active

    return quotas


def interleave_lists(lists_by_mode: list[list]) -> list:
    """Đan xen lần lượt từng ảnh của các mode (A1, B1, A2, B2, ...)."""
    merged = []
    for group in zip_longest(*lists_by_mode):
        for item in group:
            if item is not None:
                merged.append(item)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_raw", help="Thư mục nguồn chứa các mode")
    ap.add_argument("--dst", default="dataset", help="Thư mục xuất dataset")
    ap.add_argument(
        "--modes",
        nargs="+",
        default=DEFAULT_MODES,
        help="Danh sách thư mục mode cần lấy (mặc định: normal_driving recover_wiggle_driving)",
    )
    ap.add_argument("--max-total", type=int, default=250, help="Tổng số ảnh tối đa (mặc định: 250)")
    ap.add_argument("--shuffle", action="store_true", help="Xáo trộn ngẫu nhiên thay vì xếp đan xen")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)

    by_mode = {}
    for m in args.modes:
        items = collect_mode_items(src_root, m)
        if items:
            by_mode[m] = items
        else:
            print(f"[!] Bỏ qua '{m}' (không có thư mục hoặc 0 ảnh)")

    if not by_mode:
        print(f"Không tìm thấy ảnh nào trong {src_root}")
        return

    counts = {m: len(items) for m, items in by_mode.items()}
    quotas = allocate_quotas(counts, args.max_total)

    sampled_per_mode = [
        uniform_subsample(by_mode[m], quotas[m])
        for m in by_mode
    ]

    final_items = interleave_lists(sampled_per_mode)
    if args.shuffle:
        random.Random(args.seed).shuffle(final_items)

    img_dir = dst_root / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = dst_root / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "mode", "cmd_speed", "cmd_angle", "label_angle", "orig_file"])
        for i, (src_path, mode, row) in enumerate(final_items, start=1):
            ext = src_path.suffix.lower()
            new_name = f"{i:06d}{ext}"
            shutil.copy2(src_path, img_dir / new_name)
            rel_orig = str(src_path.relative_to(src_root))
            w.writerow([
                new_name,
                mode,
                row.get("speed", ""),
                row.get("angle", ""),
                "",
                rel_orig,
            ])

    print(f"Đã gom {len(final_items)}/{sum(counts.values())} ảnh -> {img_dir}")
    print(f"Manifest: {manifest_path}")
    for m in by_mode:
        print(f"  {m}: lấy {quotas[m]} / {counts[m]} ảnh")


if __name__ == "__main__":
    main()