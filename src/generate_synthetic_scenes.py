"""Sinh dữ liệu ảnh cảnh nhiều vật tự tạo (chỉ dành cho tập train).

Tách nền các mẫu vật thuộc riêng tập train (không dùng val/test) rồi dán lên nền bàn/khay/sàn
tổng hợp có đổ bóng, xoay nghiêng, che khuất một phần và vật gây nhiễu (bình thủy tinh không
gắn nhãn) để tăng khả năng đếm nhiều vật cùng lúc.
"""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"

# Chỉ lấy vật mẫu từ tập TRAIN (tách biệt hoàn toàn với val và test)
TRAIN_CUTOUT_SOURCES = [
    # (filename_in_train, box_idx, class_id, bg_mode)
    ("chai_nhua_plasticbottlesupplier_74763388.jpg", 0, 0, "white"),
    ("chai_nhua_plasticbottlesupplier_74763400.jpg", 0, 0, "white"),
    ("chai_nhua_plasticbottlesupplier_74763402.jpg", 0, 0, "white"),
    ("chai_nhua_plasticbottlesupplier_74763409.jpg", 0, 0, "white"),
    ("chai_nhua_plasticbottlesupplier_74763409.jpg", 1, 0, "white"),
    ("chai_nhua_mdevicente_31071117.jpg", 0, 0, "grabcut"),
    ("chai_nhua_pranavshivakumar_78142158.jpg", 0, 0, "grabcut"),
    ("chai_nhua_marulaboy_8384395.jpg", 0, 0, "dark"),
    ("chai_nhua_lolajapas_132574860.jpg", 0, 0, "grabcut"),
    ("lon_nhom_bert_hickman_stoneridge_engineer_28083081.jpg", 0, 1, "white"),
    ("lon_nhom_infrogmation_203690456.jpg", 0, 1, "grabcut_hull"),
    ("lon_nhom_prince_roy_28208469.jpg", 0, 1, "grabcut_hull"),
    ("lon_nhom_rryanbu_146512539.jpg", 0, 1, "grabcut_hull"),
    ("lon_nhom_rryanbu_146531218.jpg", 0, 1, "grabcut_hull"),
    ("lon_nhom_bertrouf_28960991.jpg", 0, 1, "grabcut"),
    ("hop_giay_ajuliette102_102333370.jpg", 0, 2, "white"),
    ("hop_giay_ajuliette102_102333385.jpg", 0, 2, "white"),
    ("hop_giay_tiia_monto_61738003.jpg", 0, 2, "grabcut"),
    ("hop_giay_veganbaking_net_from_usa_35716830.jpg", 0, 2, "grabcut"),
    ("hop_giay_veganbaking_net_from_usa_35716832.jpg", 0, 2, "grabcut_hull"),
    ("hop_giay_veganbaking_net_from_usa_35716833.jpg", 0, 2, "grabcut"),
    # Vật nhiễu thủy tinh từ tập train (class_id = -1 -> không ghi nhãn)
    ("hard_negative_veraart27_106243767.jpg", -1, -1, "grabcut"),
    ("hard_negative_cogdogblog_57001777.jpg", -1, -1, "grabcut"),
]

# Vùng cắt (x1, y1, x2, y2 chuẩn hoá) cho các ảnh nhiễu không có nhãn
NEGATIVE_CROPS = {
    "hard_negative_veraart27_106243767.jpg": (0.22, 0.08, 0.80, 0.94),
    "hard_negative_cogdogblog_57001777.jpg": (0.55, 0.26, 0.93, 1.00),
}


def extract_cutout(img_path: Path, lbl_path: Path, box_idx: int, bg_mode: str) -> Image.Image | None:
    if not img_path.exists():
        return None
    img = Image.open(img_path).convert("RGB")
    w_img, h_img = img.size

    if box_idx >= 0 and lbl_path.exists():
        lines = [l.strip().split() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if box_idx >= len(lines):
            return None
        _, cx, cy, bw, bh = map(float, lines[box_idx])
        x1 = max(0, int((cx - bw / 2 - 0.02) * w_img))
        y1 = max(0, int((cy - bh / 2 - 0.02) * h_img))
        x2 = min(w_img, int((cx + bw / 2 + 0.02) * w_img))
        y2 = min(h_img, int((cy + bh / 2 + 0.02) * h_img))
    else:
        nx1, ny1, nx2, ny2 = NEGATIVE_CROPS.get(img_path.name, (0.25, 0.05, 0.75, 0.92))
        x1, y1, x2, y2 = int(w_img * nx1), int(h_img * ny1), int(w_img * nx2), int(h_img * ny2)

    crop = img.crop((x1, y1, x2, y2))
    arr = np.array(crop)
    ch, cw = arr.shape[:2]
    if ch < 30 or cw < 20:
        return None

    if bg_mode == "white":
        # Flood-fill only the exterior near-white border so white highlights inside bottles stay intact
        h_c, w_c = arr.shape[:2]
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        ff_mask = np.zeros((h_c + 2, w_c + 2), np.uint8)
        bg_mask = np.zeros((h_c, w_c), np.uint8)
        for sx, sy in [(0, 0), (w_c - 1, 0), (0, h_c - 1), (w_c - 1, h_c - 1)]:
            if gray[sy, sx] > 210:
                tmp = ff_mask.copy()
                # FIXED_RANGE so với điểm gốc ở góc, tránh tràn dần qua gradient vào thân vật
                flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
                cv2.floodFill(arr.copy(), tmp, (sx, sy), (0, 0, 0), (14, 14, 14), (14, 14, 14), flags)
                bg_mask = np.maximum(bg_mask, tmp[1:-1, 1:-1])
        if np.mean(bg_mask > 0) < 0.05:
            border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
            dist = np.linalg.norm(arr.astype(np.float32) - np.median(border, axis=0), axis=2)
            mask = (dist > 20).astype(np.uint8) * 255
        else:
            mask = (255 - bg_mask).astype(np.uint8)
    elif bg_mode == "dark":
        dist = np.linalg.norm(arr.astype(np.float32), axis=2)
        mask = (dist > 36).astype(np.uint8) * 255
    else:
        gc_mask = np.zeros((ch, cw), np.uint8)
        rect = (max(2, int(cw * 0.06)), max(2, int(ch * 0.04)), max(10, int(cw * 0.88)), max(10, int(ch * 0.92)))
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(arr, gc_mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
            mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 255).astype(np.uint8)
        except Exception:
            mask = np.full((ch, cw), 255, dtype=np.uint8)

    # Keep only the largest connected foreground component to avoid stray background blobs
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats((mask > 128).astype(np.uint8))
    if num_lbl > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(lbl_map == largest, 255, 0).astype(np.uint8)
    # Lấp lỗ thủng bên trong vật; với lon/hộp thân lồi bị cắt khuyết thì dùng bao lồi
    if bg_mode in ("white", "dark"):
        pad = cv2.copyMakeBorder(mask, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=0)
        pad = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        mask = pad[12:-12, 12:-12]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        outer = max(contours, key=cv2.contourArea)
        if bg_mode == "grabcut_hull":
            outer = cv2.convexHull(outer)
        mask = cv2.drawContours(np.zeros_like(mask), [outer], -1, 255, thickness=cv2.FILLED)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)

    # Fallback if foreground collapsed
    if np.mean(mask > 128) < 0.15:
        mask = np.full((ch, cw), 255, dtype=np.uint8)

    # Tight trim around active mask
    ys, xs = np.where(mask > 64)
    if len(xs) == 0 or len(ys) == 0:
        return None
    tx1, tx2 = int(xs.min()), int(xs.max()) + 1
    ty1, ty2 = int(ys.min()), int(ys.max()) + 1
    rgba = np.dstack([arr[ty1:ty2, tx1:tx2], mask[ty1:ty2, tx1:tx2]])
    return Image.fromarray(rgba, mode="RGBA")


def make_table_background(rng: random.Random, w: int = 640, h: int = 480) -> Image.Image:
    style = rng.choice(["wood", "metal_tray", "concrete", "green_mat", "office_desk"])
    base_colors = {
        "wood": (rng.randint(135, 175), rng.randint(95, 130), rng.randint(60, 90)),
        "metal_tray": (rng.randint(165, 200), rng.randint(172, 205), rng.randint(178, 210)),
        "concrete": (rng.randint(120, 165), rng.randint(120, 165), rng.randint(118, 160)),
        "green_mat": (rng.randint(55, 95), rng.randint(110, 155), rng.randint(65, 105)),
        "office_desk": (rng.randint(205, 238), rng.randint(200, 232), rng.randint(190, 224)),
    }
    c = np.array(base_colors[style], dtype=np.float32)
    arr = np.tile(c, (h, w, 1))
    # Add texture & lighting gradient
    gx = np.linspace(rng.uniform(-22, 22), rng.uniform(-22, 22), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(-18, 18), rng.uniform(-18, 18), h, dtype=np.float32)[:, None, None]
    noise = np.random.default_rng(rng.randint(0, 99999)).normal(0, 7.5, (h, w, 3)).astype(np.float32)
    arr = arr + gx + gy + noise
    if style == "wood":
        for y in range(0, h, rng.randint(14, 28)):
            arr[y:y + 2, :, :] *= rng.uniform(0.86, 0.94)
    elif style == "metal_tray":
        # Subtle tray rim
        arr[:22, :] *= 0.85
        arr[-22:, :] *= 0.85
        arr[:, :22] *= 0.85
        arr[:, -22:] *= 0.85
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    # Add a few random background clutter lines/cards (not bottles/cans)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(1, 3)):
        rx1 = rng.randint(0, w - 80)
        ry1 = rng.randint(0, h - 60)
        rx2 = rx1 + rng.randint(40, 140)
        ry2 = ry1 + rng.randint(25, 90)
        col = tuple(rng.randint(80, 220) for _ in range(3))
        draw.rectangle([rx1, ry1, rx2, ry2], fill=col, outline=(60, 60, 60))
    return img.filter(ImageFilter.GaussianBlur(radius=0.6))


def main() -> None:
    rng = random.Random(42)
    cutouts: list[tuple[int, Image.Image]] = []
    for fname, bidx, cid, mode in TRAIN_CUTOUT_SOURCES:
        im_p = DS_DIR / "images" / "train" / fname
        lb_p = DS_DIR / "labels" / "train" / f"{Path(fname).stem}.txt"
        co = extract_cutout(im_p, lb_p, bidx, mode)
        if co is not None:
            cutouts.append((cid, co))

    pos_cutouts = [(cid, im) for cid, im in cutouts if cid >= 0]
    neg_cutouts = [(cid, im) for cid, im in cutouts if cid < 0]
    print(f"Prepared {len(pos_cutouts)} positive + {len(neg_cutouts)} hard-negative cutouts solely from train.")

    manifest_p = ROOT / "docs" / "data_manifest.csv"
    with manifest_p.open(encoding="utf-8") as fh:
        manifest_rows = [r for r in csv.DictReader(fh) if r.get("source_type") != "self_synthetic"]

    # Update verified_boxes for 35716835
    for r in manifest_rows:
        if r["image_id"] == "hop_giay_veganbaking_net_from_usa_35716835.jpg":
            r["verified_boxes"] = "5"

    # Remove previously generated synthetic files if re-running
    for old in (DS_DIR / "images" / "train").glob("synth_*.jpg"):
        old.unlink()
    for old in (DS_DIR / "labels" / "train").glob("synth_*.txt"):
        old.unlink()

    num_scenes = 72
    W, H = 640, 480
    for idx in range(1, num_scenes + 1):
        bg = make_table_background(rng, W, H).convert("RGBA")
        is_empty_hard = (idx % 12 == 0)  # 6 pure hard-negative scenes with glass bottle only
        n_objs = 0 if is_empty_hard else rng.randint(2, 5)

        placed_boxes = []
        chosen = []
        if is_empty_hard and neg_cutouts:
            chosen = [rng.choice(neg_cutouts) for _ in range(rng.randint(1, 2))]
        else:
            # Mix classes on the same tray!
            chosen = [rng.choice(pos_cutouts) for _ in range(n_objs)]
            if neg_cutouts and rng.random() < 0.25:
                chosen.append(rng.choice(neg_cutouts))

        rng.shuffle(chosen)
        occupied: list[tuple[int, int, int, int]] = []
        for cid, co in chosen:
            # Random scale & mild rotation
            target_h = rng.randint(120, 290)
            scale = target_h / max(1, co.height)
            nw = max(24, int(co.width * scale))
            nh = max(28, int(co.height * scale))
            if nw > W - 40:
                s2 = (W - 40) / nw
                nw, nh = int(nw * s2), int(nh * s2)
            item = co.resize((nw, nh), Image.Resampling.BILINEAR)
            if rng.random() < 0.55:
                angle = rng.uniform(-22, 22)
                item = item.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR)
            if rng.random() < 0.5:
                item = item.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            # Brightness jitter on pasted object to blend with lighting
            rgb_part = ImageEnhance.Brightness(item.convert("RGB")).enhance(rng.uniform(0.78, 1.15))
            item = Image.merge("RGBA", (*rgb_part.split(), item.getchannel("A")))

            iw, ih = item.size
            if iw >= W - 20 or ih >= H - 20:
                continue

            # Try placing without excessive overlap (> 35% IoU)
            best_pos = None
            for _ in range(25):
                px = rng.randint(10, W - iw - 10)
                py = rng.randint(10, H - ih - 10)
                ok = True
                for ox1, oy1, ox2, oy2 in occupied:
                    ix1, iy1 = max(px, ox1), max(py, oy1)
                    ix2, iy2 = min(px + iw, ox2), min(py + ih, oy2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter / max(1, min(iw * ih, (ox2 - ox1) * (oy2 - oy1))) > 0.30:
                        ok = False
                        break
                if ok:
                    best_pos = (px, py)
                    break
            if best_pos is None:
                best_pos = (rng.randint(10, W - iw - 10), rng.randint(10, H - ih - 10))
            px, py = best_pos
            occupied.append((px, py, px + iw, py + ih))

            # Soft drop shadow
            alpha = item.getchannel("A")
            shadow = Image.new("RGBA", (iw, ih), (15, 18, 22, 0))
            shadow.putalpha(alpha.point(lambda v: int(v * 0.35)))
            shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))
            bg.alpha_composite(shadow, (min(W - iw, px + 6), min(H - ih, py + 7)))
            bg.alpha_composite(item, (px, py))

            if cid >= 0:
                # Tight bbox from rotated alpha mask
                a_arr = np.array(alpha)
                ys, xs = np.where(a_arr > 48)
                if len(xs) > 5 and len(ys) > 5:
                    bx1 = (px + int(xs.min())) / W
                    by1 = (py + int(ys.min())) / H
                    bx2 = (px + int(xs.max())) / W
                    by2 = (py + int(ys.max())) / H
                    cx = max(0.0, min(1.0, (bx1 + bx2) / 2))
                    cy = max(0.0, min(1.0, (by1 + by2) / 2))
                    bw = max(0.01, min(1.0, bx2 - bx1))
                    bh = max(0.01, min(1.0, by2 - by1))
                    placed_boxes.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        out_rgb = bg.convert("RGB")
        # Mild global camera exposure/contrast variation
        out_rgb = ImageEnhance.Contrast(out_rgb).enhance(rng.uniform(0.9, 1.12))
        fname = f"synth_tray_{idx:03d}.jpg"
        out_rgb.save(DS_DIR / "images" / "train" / fname, format="JPEG", quality=90)
        (DS_DIR / "labels" / "train" / f"synth_tray_{idx:03d}.txt").write_text(
            "\n".join(placed_boxes) + ("\n" if placed_boxes else ""),
            encoding="utf-8",
        )
        manifest_rows.append({
            "image_id": fname,
            "primary_class": "hard_negative" if is_empty_hard else "multi_object",
            "author_key": f"self_synth_scene_{idx:03d}",
            "pageid": "local_synthetic",
            "wikimedia_title": f"Local synthetic tray scene #{idx}",
            "source_url": "local://src/generate_synthetic_scenes.py",
            "license": "CC BY-SA 4.0 (ghép từ ảnh Wikimedia trong train)",
            "width": str(W),
            "height": str(H),
            "dhash": "",
            "query": "self_synthetic",
            "curated_keep": "1",
            "split": "train",
            "source_type": "self_synthetic",
            "draft_boxes": str(len(placed_boxes)),
            "verified_boxes": str(len(placed_boxes)),
            "labeling_method": "synthetic_alpha_mask_exact",
        })

    with manifest_p.open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(manifest_rows)

    print(f"Generated {num_scenes} self-created multi-object scenes in dataset/images/train/.")


if __name__ == "__main__":
    main()
