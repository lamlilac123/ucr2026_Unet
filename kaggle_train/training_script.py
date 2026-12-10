import os
import glob
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import onnx
import onnxruntime as ort

cv2.setNumThreads(0)  # tránh cv2 tranh CPU với DataLoader workers

# ==============================================================================
# 1. CẤU HÌNH THAM SỐ
# ==============================================================================
# ==============================================================================
# 1. CẤU HÌNH THAM SỐ (CHUẨN CHO ẢNH 90 DỌC x 320 NGANG)
# ==============================================================================
DATA_DIR = "/kaggle/input/datasets/lamlilac111223/demomap1"
WORK_DIR = "/kaggle/working"
NUM_CLASSES = 2              # Sửa thành 2 vì mask chỉ có [0, 1] (để 3 nếu có thêm class 2)
IMG_SIZE = (320, 96)         # (Width=320, Height=96) -> Giữ nguyên tỷ lệ 320x90 và chia hết cho 32
BATCH_SIZE = 32
EPOCHS = 70                  # Chu kỳ Cosine: 10 + 20 + 40 = 70
LEARNING_RATE = 1e-3
MIN_LR = 1e-6
T_0 = 10
T_MULT = 2
NUM_WORKERS = 4              # Kaggle T4 có 2-4 vCPU, để 2 tránh nghẽn overhead
GRAD_CLIP = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = False              # Ảnh 96x320 cực nhẹ, dùng FP32 ổn định tuyệt đối cho DiceLoss
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True   # input cố định -> cuDNN tự chọn kernel nhanh nhất

CLASS_COLORS = np.array([
    [0, 0, 0],
    [0, 255, 0],
    [255, 0, 0]
], dtype=np.uint8)

print(f"🚀 Thiết bị: {DEVICE} | AMP (FP16): {USE_AMP}")
if DEVICE.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    print("   ⚠️ Không thấy CUDA! Kaggle: Settings -> Accelerator -> GPU T4/P100.")

# ==============================================================================
# 2. TÌM CẶP ẢNH - MASK
# ==============================================================================
def get_image_mask_pairs(split_dir):
    all_files = glob.glob(os.path.join(split_dir, "**", "*.*"), recursive=True)
    img_paths, mask_paths = [], []

    candidate_imgs = [
        f for f in all_files
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        and '_mask' not in os.path.basename(f).lower()
        and '/masks/' not in f.replace('\\', '/').lower()
        and '/labels/' not in f.replace('\\', '/').lower()
    ]
    candidate_imgs.sort()

    for img_p in candidate_imgs:
        base_name = os.path.splitext(os.path.basename(img_p))[0]
        folder = os.path.dirname(img_p)
        possible_masks = [
            os.path.join(folder, f"{base_name}_mask.png"),
            os.path.join(folder, f"{base_name}.png"),
            os.path.join(split_dir, "masks", f"{base_name}.png"),
            os.path.join(split_dir, "labels", f"{base_name}.png"),
        ]
        found_mask = None
        for m_p in possible_masks:
            if os.path.exists(m_p) and m_p != img_p:
                found_mask = m_p
                break
        if found_mask:
            img_paths.append(img_p)
            mask_paths.append(found_mask)
    return img_paths, mask_paths

train_imgs, train_masks = get_image_mask_pairs(os.path.join(DATA_DIR, "train"))
valid_imgs, valid_masks = get_image_mask_pairs(os.path.join(DATA_DIR, "valid"))

print(f"📂 Tìm thấy: {len(train_imgs)} cặp Train | {len(valid_imgs)} cặp Valid")
assert len(train_imgs) > 0, "❌ Không tìm thấy ảnh train! Kiểm tra lại DATA_DIR."

sample_mask = cv2.imread(train_masks[0], cv2.IMREAD_GRAYSCALE)
print(f"🔍 Các giá trị ID pixel trong mask mẫu: {np.unique(sample_mask)}")

# ==============================================================================
# 3. AUGMENTATION RIÊNG CHO XE PHÂN LÀN
#    Nguyên tắc: KHÔNG flip, KHÔNG đổi hue/saturation mạnh, độ sáng chỉ dao động
#    trong khoảng "sáng bình thường" <-> "bóng râm hơi tối".
#    Mọi phép biến đổi màu đều nhân đều 3 kênh RGB -> màu xanh vẫn là xanh.
# ==============================================================================
# AUG-BEGIN
AUG_CFG = {
    # p = xác suất áp dụng của từng phép (độc lập nhau)
    "p": {"geometric": 0.5, "light": 0.8, "shade": 0.25, "shadow": 0.4,
          "snow": 0.3, "blur": 0.2, "noise": 0.3, "wb": 0.3},
    # Rung lắc camera: xoay/zoom/dịch rất nhẹ (xe chạy gập ghềnh)
    "geometric": {"rot": 4.0, "scale": 0.08, "shift": 0.05},
    # Ánh sáng thay đổi nhẹ
    "light": {"brightness": (0.85, 1.15), "contrast": (0.9, 1.1), "gamma": (0.85, 1.15)},
    # Cả khung hình vào vùng bóng râm: tối đi 8-30%
    "shade": {"factor": (0.70, 0.92)},
    # Bóng đổ cục bộ (cây, cột, tòa nhà) lên mặt đường
    "shadow": {"count": (1, 2), "strength": (0.20, 0.50), "blur_frac": (0.02, 0.06)},
    # Tuyết rơi: mật độ = tỉ lệ pixel là hạt tuyết
    "snow": {"density": (0.002, 0.010), "streak_len": (1, 3), "tilt": 20.0,
             "opacity": (0.5, 0.9), "haze": (0.0, 0.08)},
    "blur": {"sigma": (0.3, 1.0)},
    "noise": {"std": (0.003, 0.02)},
    # Cân bằng trắng lệch cực nhẹ (±3% mỗi kênh) -> không thể xanh thành vàng
    "wb": {"gain": 0.03},
}


def _line_kernel(length, angle_deg):
    """Kernel là 1 đoạn thẳng gần dọc, nghiêng angle_deg -> làm hạt tuyết thành vệt rơi."""
    k = np.zeros((length, length), np.float32)
    c = length // 2
    rad = np.deg2rad(angle_deg)
    dx, dy = np.sin(rad) * c, np.cos(rad) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k


class LaneAugmenter:
    """Mỗi phép nhận (img float32 [0,1] RGB, mask uint8, rng) và trả lại (img, mask)."""

    def __init__(self, cfg=AUG_CFG):
        self.cfg = cfg
        self.steps = {
            "geometric": self.geometric,
            "light": self.light,
            "shade": self.shade,
            "shadow": self.shadow,
            "snow": self.snow,
            "blur": self.blur,
            "noise": self.noise,
            "wb": self.white_balance,
        }

    def __call__(self, img, mask, rng, only=None):
        for name, fn in self.steps.items():
            if only is not None:
                if name != only:
                    continue
            elif rng.random() >= self.cfg["p"][name]:
                continue
            img, mask = fn(img, mask, rng)
        return np.clip(img, 0.0, 1.0), mask

    # --- 1. Hình học nhẹ: ảnh dùng bilinear, mask BẮT BUỘC nearest ---
    def geometric(self, img, mask, rng):
        c = self.cfg["geometric"]
        h, w = img.shape[:2]
        angle = rng.uniform(-c["rot"], c["rot"])
        scale = rng.uniform(1 - c["scale"], 1 + c["scale"])
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        M[0, 2] += rng.uniform(-c["shift"], c["shift"]) * w
        M[1, 2] += rng.uniform(-c["shift"], c["shift"]) * h
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT_101)
        return img, mask

    # --- 2. Ánh sáng thay đổi nhẹ: gamma + contrast + brightness ---
    def light(self, img, mask, rng):
        c = self.cfg["light"]
        img = np.power(np.clip(img, 0, 1), rng.uniform(*c["gamma"]))
        m = img.mean()
        img = (img - m) * rng.uniform(*c["contrast"]) + m
        img = img * rng.uniform(*c["brightness"])
        return img, mask

    # --- 3. Vào vùng bóng râm: tối đều cả khung hình ---
    def shade(self, img, mask, rng):
        return img * rng.uniform(*self.cfg["shade"]["factor"]), mask

    # --- 4. Bóng đổ cục bộ: đa giác lồi, viền mờ, tối dần ---
    def shadow(self, img, mask, rng):
        c = self.cfg["shadow"]
        h, w = img.shape[:2]
        for _ in range(int(rng.integers(c["count"][0], c["count"][1] + 1))):
            n = int(rng.integers(3, 7))
            pts = np.stack([rng.uniform(-0.2, 1.2, n) * w,
                            rng.uniform(-0.2, 1.2, n) * h], axis=1).astype(np.int32)
            poly = np.zeros((h, w), np.float32)
            cv2.fillPoly(poly, [cv2.convexHull(pts)], 1.0)
            poly = cv2.GaussianBlur(poly, (0, 0), rng.uniform(*c["blur_frac"]) * w)
            img = img * (1.0 - rng.uniform(*c["strength"]) * poly)[..., None]
        return img, mask

    # --- 5. Tuyết rơi: hạt nhỏ + hạt to + vệt rơi nghiêng + sương mờ nhẹ ---
    def snow(self, img, mask, rng):
        c = self.cfg["snow"]
        h, w = img.shape[:2]
        d = rng.uniform(*c["density"])

        def points(density):
            layer = np.zeros((h, w), np.float32)
            n = max(1, int(h * w * density))
            layer[rng.integers(0, h, n), rng.integers(0, w, n)] = 1.0
            return layer

        small = points(d)
        big = cv2.dilate(points(d * 0.25),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        layer = np.maximum(small, big)

        length = int(rng.integers(c["streak_len"][0], c["streak_len"][1] + 1)) * 2 + 1
        layer = cv2.filter2D(layer, -1, _line_kernel(length, rng.uniform(-c["tilt"], c["tilt"])))
        layer = cv2.GaussianBlur(np.clip(layer, 0, 1), (0, 0), 0.7)

        alpha = np.clip(layer * rng.uniform(*c["opacity"]), 0, 1)[..., None]
        img = img * (1 - alpha) + 0.95 * alpha

        haze = rng.uniform(*c["haze"])  # trời tuyết thường hơi mờ, bớt tương phản
        img = img * (1 - haze) + 0.85 * haze
        return img, mask  # mask giữ nguyên: tuyết che làn nhưng nhãn vẫn đúng

    # --- 6. Mờ nhẹ (rung camera / lấy nét) ---
    def blur(self, img, mask, rng):
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(*self.cfg["blur"]["sigma"])), mask

    # --- 7. Nhiễu cảm biến ---
    def noise(self, img, mask, rng):
        std = rng.uniform(*self.cfg["noise"]["std"])
        return img + rng.normal(0, std, img.shape).astype(np.float32), mask

    # --- 8. Lệch cân bằng trắng cực nhẹ ---
    def white_balance(self, img, mask, rng):
        g = self.cfg["wb"]["gain"]
        gains = rng.uniform(1 - g, 1 + g, 3).astype(np.float32)
        return img * gains, mask
# AUG-END


# ==============================================================================
# 4. DATASET & DATALOADER
# ==============================================================================
class RoboflowSegDataset(Dataset):
    def __init__(self, img_paths, mask_paths, img_size=(256, 256),
                 augmenter=None, return_raw=False):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.augmenter = augmenter
        self.return_raw = return_raw
        self.rng = np.random.default_rng()
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self):
        return len(self.img_paths)

    def load(self, idx):
        img = cv2.cvtColor(cv2.imread(self.img_paths[idx]), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
        return img, mask

    def __getitem__(self, idx):
        img, mask = self.load(idx)
        img_f = img.astype(np.float32) / 255.0
        if self.augmenter is not None:
            img_f, mask = self.augmenter(img_f, mask, self.rng)
        mask = np.clip(mask, 0, NUM_CLASSES - 1)

        img_norm = (img_f - self.mean) / self.std
        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1).copy()).float()
        mask_tensor = torch.from_numpy(mask.copy()).long()
        if self.return_raw:
            return img_tensor, mask_tensor, (img_f * 255).astype(np.uint8)
        return img_tensor, mask_tensor


def worker_init_fn(worker_id):
    # Mỗi worker một seed riêng, nếu không các worker sẽ augment giống hệt nhau
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))


train_dataset = RoboflowSegDataset(train_imgs, train_masks, IMG_SIZE, augmenter=LaneAugmenter())
valid_dataset = RoboflowSegDataset(valid_imgs, valid_masks, IMG_SIZE, augmenter=None)

loader_kwargs = dict(num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
                     persistent_workers=NUM_WORKERS > 0, worker_init_fn=worker_init_fn)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **loader_kwargs)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)

# ==============================================================================
# 5. MINH HỌA TỪNG PHÉP AUGMENTATION
# ==============================================================================
def decode_mask_to_rgb(mask_2d):
    return CLASS_COLORS[mask_2d]


def visualize_augmentations(img_paths, mask_paths, idx=0, seed=0):
    base = RoboflowSegDataset(img_paths, mask_paths, IMG_SIZE)
    img_u8, mask = base.load(idx)
    img_f = img_u8.astype(np.float32) / 255.0
    aug = LaneAugmenter()

    panels = [("Ảnh gốc", img_f, mask)]
    for name in aug.steps:
        out, m = aug(img_f.copy(), mask.copy(), np.random.default_rng(seed), only=name)
        panels.append((name, out, m))
    out, m = aug(img_f.copy(), mask.copy(), np.random.default_rng(seed + 1))
    panels.append(("Pipeline đầy đủ (ngẫu nhiên)", out, m))

    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
    fig.suptitle("TỪNG PHÉP AUGMENTATION (overlay mask để kiểm tra nhãn vẫn khớp)",
                 fontsize=14, fontweight="bold")
    for ax, (title, im, m) in zip(axes.ravel(), panels):
        im_u8 = (np.clip(im, 0, 1) * 255).astype(np.uint8)
        ax.imshow(cv2.addWeighted(im_u8, 0.75, decode_mask_to_rgb(m), 0.25, 0))
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


visualize_augmentations(train_imgs, train_masks, idx=0)

# ==============================================================================
# 6. MODEL, LOSS, OPTIMIZER, SCHEDULER, AMP
# ==============================================================================
model = smp.Unet(
    encoder_name="timm-mobilenetv3_small_100",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES,
    activation=None
).to(DEVICE)
model = model.to(memory_format=torch.channels_last)  # nhanh hơn trên Tensor Core khi dùng FP16

ce_loss_fn = nn.CrossEntropyLoss()
dice_loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True)


def criterion(logits, targets):
    logits = logits.float()  # tính loss bằng FP32 cho ổn định số học
    return 0.5 * ce_loss_fn(logits, targets) + 0.5 * dice_loss_fn(logits, targets)


optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=T_0, T_mult=T_MULT, eta_min=MIN_LR
)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

cycle_ends, acc, length = [], 0, T_0
while acc < EPOCHS:
    acc += length
    cycle_ends.append(acc)
    length *= T_MULT
print(f"🔁 Warm restarts: LR về lại {LEARNING_RATE} sau các epoch {cycle_ends[:-1]}; "
      f"chu kỳ cuối kết thúc ở epoch {cycle_ends[-1]} (EPOCHS={EPOCHS})")


def evaluate(loader):
    """mIoU tính trên confusion matrix của TOÀN tập valid (chính xác hơn trung bình theo batch)."""
    model.eval()
    val_loss = 0.0
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            masks = masks.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                outputs = model(imgs)
            val_loss += criterion(outputs, masks).item() * imgs.size(0)
            preds = outputs.argmax(1)
            idx = masks.flatten() * NUM_CLASSES + preds.flatten()
            conf += torch.bincount(idx, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
    tp = conf.diag().float()
    union = (conf.sum(0) + conf.sum(1)).float() - tp
    valid = union > 0
    iou = torch.where(valid, tp / union.clamp(min=1), torch.zeros_like(tp))
    miou = iou[valid].mean().item() if valid.any() else 0.0
    return val_loss / len(loader.dataset), miou, iou.cpu().numpy()


# ==============================================================================
# 7. VÒNG LẶP HUẤN LUYỆN
# ==============================================================================
history = {"train_loss": [], "val_loss": [], "val_miou": [], "lr": []}
best_miou = 0.0
best_model_path = os.path.join(WORK_DIR, "best_unet_mobilenetv3_320x96.pth")
last_model_path = os.path.join(WORK_DIR, "last_unet_mobilenetv3.pth")
iters_per_epoch = len(train_loader)

print("\n🔥 BẮT ĐẦU HUẤN LUYỆN...")
start_time = time.time()

for epoch in range(EPOCHS):
    ep_start = time.time()
    model.train()
    running = torch.zeros((), device=DEVICE)
    n_seen = 0

    for i, (imgs, masks) in enumerate(train_loader):
        imgs = imgs.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            outputs = model(imgs)
        loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # để clip gradient trên giá trị thật
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step(epoch + (i + 1) / iters_per_epoch)  # cập nhật LR theo từng iteration

        running += loss.detach() * imgs.size(0)
        n_seen += imgs.size(0)

    train_loss = running.item() / n_seen
    val_loss, val_miou, class_iou = evaluate(valid_loader)
    cur_lr = optimizer.param_groups[0]["lr"]

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_miou"].append(val_miou)
    history["lr"].append(cur_lr)

    torch.save(model.state_dict(), last_model_path)
    flag = ""
    if val_miou > best_miou:
        best_miou = val_miou
        torch.save(model.state_dict(), best_model_path)
        flag = "⭐ [Saved Best]"

    print(f"Epoch [{epoch + 1:02d}/{EPOCHS}] | LR: {cur_lr:.2e} | "
          f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
          f"mIoU: {val_miou * 100:.2f}% | {time.time() - ep_start:.1f}s {flag}")
    if flag:
        print("      IoU từng lớp: " + " | ".join(f"c{k}: {v * 100:.1f}%" for k, v in enumerate(class_iou)))

print(f"\n✅ HOÀN TẤT TRONG {time.time() - start_time:.1f}s! Best Val mIoU: {best_miou * 100:.2f}%")

# ==============================================================================
# 8. BIỂU ĐỒ QUÁ TRÌNH HỌC
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 4.5))
ax1.plot(history["train_loss"], label="Train Loss", linewidth=2)
ax1.plot(history["val_loss"], label="Val Loss", linewidth=2)
ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.grid(True, ls="--", alpha=0.5); ax1.legend()

ax2.plot([m * 100 for m in history["val_miou"]], label="Val mIoU (%)", color="#2ca02c", linewidth=2)
ax2.axhline(best_miou * 100, color="r", ls=":", label=f"Best: {best_miou * 100:.2f}%")
ax2.set_title("Val mIoU"); ax2.set_xlabel("Epoch"); ax2.grid(True, ls="--", alpha=0.5); ax2.legend()

ax3.plot(history["lr"], color="#9467bd", linewidth=2)
ax3.set_yscale("log")
ax3.set_title("Learning rate (cosine warm restarts)"); ax3.set_xlabel("Epoch")
ax3.grid(True, ls="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ==============================================================================
# 9. TRỰC QUAN HÓA DỰ ĐOÁN TRÊN TẬP VALID
# ==============================================================================
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()


def visualize_predictions(img_paths, mask_paths, num_samples=4):
    ds = RoboflowSegDataset(img_paths, mask_paths, IMG_SIZE, augmenter=None, return_raw=True)
    fig, axes = plt.subplots(num_samples, 4, figsize=(15, 3.5 * num_samples))
    fig.suptitle("ẢNH GỐC - NHÃN THẬT - DỰ ĐOÁN - OVERLAY", fontsize=14, fontweight="bold")
    indices = np.linspace(0, len(ds) - 1, min(num_samples, len(ds)), dtype=int)

    with torch.no_grad():
        for row, idx in enumerate(indices):
            img_t, mask_t, raw_img = ds[idx]
            x = img_t.unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(x)
            pred = logits.argmax(1).squeeze(0).cpu().numpy()
            gt_rgb, pred_rgb = decode_mask_to_rgb(mask_t.numpy()), decode_mask_to_rgb(pred)
            overlay = cv2.addWeighted(raw_img, 0.6, pred_rgb, 0.4, 0)
            for col, (im, title) in enumerate([(raw_img, "1. Ảnh đầu vào"), (gt_rgb, "2. Nhãn thật"),
                                               (pred_rgb, "3. Model dự đoán"), (overlay, "4. Chồng lớp")]):
                axes[row, col].imshow(im)
                axes[row, col].set_title(title)
                axes[row, col].axis("off")
    plt.tight_layout()
    plt.show()


visualize_predictions(valid_imgs, valid_masks, num_samples=4)

# ==============================================================================
# 10. EXPORT ONNX & BENCHMARK CPU (export bằng FP32 trên CPU, không dính AMP)
# ==============================================================================
onnx_path = os.path.join(WORK_DIR, "unet_mobilenetv3_seg_320x96.onnx")
model_cpu = model.to("cpu").float().to(memory_format=torch.contiguous_format).eval()
dummy_input = torch.randn(1, 3, IMG_SIZE[1], IMG_SIZE[0], dtype=torch.float32) # (1, 3, 96, 320)

torch.onnx.export(
    model_cpu,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=17,
    dynamo=False,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}}
)

onnx.checker.check_model(onnx.load(onnx_path))
file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
dummy_np = dummy_input.numpy()
for _ in range(10):
    ort_session.run(None, {"input": dummy_np})
t0 = time.time()
for _ in range(100):
    ort_outs = ort_session.run(None, {"input": dummy_np})
avg_latency_ms = (time.time() - t0) / 100 * 1000

with torch.no_grad():
    pt_out = model_cpu(dummy_input).numpy()
max_diff = np.max(np.abs(pt_out - ort_outs[0]))

print("\n" + "=" * 60)
print("📦 XUẤT ONNX THÀNH CÔNG!")
print(f"   • Đường dẫn        : {onnx_path}")
print(f"   • Dung lượng       : {file_size_mb:.2f} MB")
print(f"   • Sai số PT vs ONNX: {max_diff:.6f}")
print(f"   • Tốc độ CPU       : {avg_latency_ms:.2f} ms/frame (~{1000 / avg_latency_ms:.0f} FPS)")
print("=" * 60)