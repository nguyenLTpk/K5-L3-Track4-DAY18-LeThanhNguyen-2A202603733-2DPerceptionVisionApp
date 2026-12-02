"""Đo mô hình đã chốt trên tập test giữ riêng, đối chiếu zero-shot và xuất ảnh lỗi thật."""
from __future__ import annotations

import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO, YOLOWorld

from app_logic import box_iou_xyxy, keep_unique_boxes
from tune_threshold import load_gt_xyxy

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
RUNS_DIR = ROOT / "runs"

# Mục tiêu "app dùng được", đặt trước khi đo test
TARGET_F1 = 0.75
TARGET_COUNT_MAE = 0.5

CLASS_NAMES = {0: "chai_nhua", 1: "lon_nhom", 2: "hop_giay"}
COLORS = {0: (22, 163, 74), 1: (37, 99, 235), 2: (234, 88, 12)}


def load_font(size: int):
    for path in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def evaluate_on_test(
    model,
    conf_thresh: float,
    imgsz: int,
    test_img_dir: Path,
    test_lbl_dir: Path,
) -> tuple[dict, list[dict]]:
    imgs = sorted(test_img_dir.glob("*.jpg"))
    tp = fp = fn = 0
    cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASS_NAMES}
    count_abs_err = 0
    hard_neg_total = 0
    hard_neg_fp_imgs = 0
    error_records: list[dict] = []

    # Warm-up
    if imgs:
        model.predict(str(imgs[0]), conf=conf_thresh, imgsz=imgsz, device="cpu", verbose=False)

    t0 = time.perf_counter()
    for img_p in imgs:
        gts = load_gt_xyxy(test_lbl_dir / f"{img_p.stem}.txt")
        res = model.predict(str(img_p), conf=conf_thresh, iou=0.5, imgsz=imgsz, device="cpu", verbose=False)[0]
        preds = []
        for b in res.boxes:
            cid = int(b.cls.item())
            x, y, w, h = b.xywhn[0].tolist()
            preds.append((cid, x - w / 2, y - h / 2, x + w / 2, y + h / 2, float(b.conf.item())))
        preds = [preds[i] for i in keep_unique_boxes([p[1:5] for p in preds], [p[5] for p in preds])]

        count_abs_err += abs(len(preds) - len(gts))
        if len(gts) == 0:
            hard_neg_total += 1
            if len(preds) > 0:
                hard_neg_fp_imgs += 1

        matched_gt: set[int] = set()
        img_fps = []
        img_tps = []
        for p in preds:
            p_cid, px1, py1, px2, py2, p_conf = p
            best_iou, best_gi = 0.0, -1
            for gi, (g_cid, gx1, gy1, gx2, gy2) in enumerate(gts):
                if gi in matched_gt or g_cid != p_cid:
                    continue
                iou = box_iou_xyxy((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
                if iou >= 0.5 and iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
                cls_stats[p_cid]["tp"] += 1
                img_tps.append(p)
            else:
                fp += 1
                cls_stats[p_cid]["fp"] += 1
                img_fps.append(p)

        img_fns = [gts[gi] for gi in range(len(gts)) if gi not in matched_gt]
        for g in img_fns:
            fn += 1
            cls_stats[g[0]]["fn"] += 1

        err_score = len(img_fps) + len(img_fns)
        if err_score > 0:
            # Kiểm tra xem có lỗi nhầm lớp (overlap IoU >= 0.4 với GT khác lớp) không
            confused = []
            for p in img_fps:
                for g in img_fns:
                    if box_iou_xyxy(p[1:5], g[1:5]) >= 0.4:
                        confused.append((CLASS_NAMES[g[0]], CLASS_NAMES[p[0]], p[5]))
            error_records.append({
                "image": img_p.name,
                "path": img_p,
                "gt_count": len(gts),
                "pred_count": len(preds),
                "fp": len(img_fps),
                "fn": len(img_fns),
                "err_score": err_score,
                "confused": confused,
                "gts": gts,
                "preds": preds,
                "img_fps": img_fps,
                "img_fns": img_fns,
            })

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(imgs))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mae = count_abs_err / max(1, len(imgs))

    summary = {
        "images": len(imgs),
        "gt_boxes": tp + fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "count_mae": mae,
        "hard_neg_total": hard_neg_total,
        "hard_neg_fp_imgs": hard_neg_fp_imgs,
        "ms_per_img": elapsed_ms,
        "cls_stats": cls_stats,
    }
    return summary, error_records


def draw_error_comparison(rec: dict, out_path: Path) -> None:
    """Vẽ ảnh song song: Trái = Nhãn thật (GT), Phải = Dự đoán model (kèm lỗi FP/FN)."""
    im = Image.open(rec["path"]).convert("RGB")
    w, h = im.size
    scale = min(460 / w, 400 / h)
    nw, nh = int(w * scale), int(h * scale)
    im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)

    pad = 16
    hdr = 42
    canvas = Image.new("RGB", (nw * 2 + pad * 3, nh + hdr + pad), (248, 250, 252))
    canvas.paste(im_r, (pad, hdr))
    canvas.paste(im_r, (nw + pad * 2, hdr))
    draw = ImageDraw.Draw(canvas)
    draw.font = load_font(13)

    draw.text((pad, 10), f"NHÃN THẬT (GT={rec['gt_count']})", fill=(15, 23, 42))
    draw.text(
        (nw + pad * 2, 10),
        f"DỰ ĐOÁN (Pred={rec['pred_count']} | FP={rec['fp']}, FN={rec['fn']})",
        fill=(185, 28, 28),
    )

    for cid, x1, y1, x2, y2 in rec["gts"]:
        bx1, by1, bx2, by2 = pad + x1 * nw, hdr + y1 * nh, pad + x2 * nw, hdr + y2 * nh
        draw.rectangle([bx1, by1, bx2, by2], outline=COLORS[cid], width=3)
        draw.text((bx1 + 3, max(hdr, by1 - 12)), f"GT:{CLASS_NAMES[cid]}", fill=COLORS[cid])

    ox = nw + pad * 2
    for cid, x1, y1, x2, y2, conf in rec["preds"]:
        bx1, by1, bx2, by2 = ox + x1 * nw, hdr + y1 * nh, ox + x2 * nw, hdr + y2 * nh
        is_fp = any(abs(p[1] - x1) < 1e-4 and abs(p[5] - conf) < 1e-4 for p in rec["img_fps"])
        col = (220, 38, 38) if is_fp else COLORS[cid]
        draw.rectangle([bx1, by1, bx2, by2], outline=col, width=3)
        prefix = "FP:" if is_fp else ""
        draw.text((bx1 + 3, max(hdr, by1 - 12)), f"{prefix}{CLASS_NAMES[cid]} {conf:.2f}", fill=col)

    for cid, x1, y1, x2, y2 in rec["img_fns"]:
        bx1, by1, bx2, by2 = ox + x1 * nw, hdr + y1 * nh, ox + x2 * nw, hdr + y2 * nh
        draw.rectangle([bx1, by1, bx2, by2], outline=(234, 179, 8), width=2)
        draw.text((bx1 + 3, min(hdr + nh - 14, by2 - 12)), f"BỎ SÓT:{CLASS_NAMES[cid]}", fill=(202, 138, 4))

    canvas.save(out_path, format="JPEG", quality=92)


def main() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    test_img = DS_DIR / "images" / "test"
    test_lbl = DS_DIR / "labels" / "test"
    data_yaml = DS_DIR / "data.yaml"

    final_pt = MODELS_DIR / "final.pt"
    conf_val = float((MODELS_DIR / "conf.txt").read_text(encoding="utf-8-sig").strip())

    model = YOLO(str(final_pt))
    imgsz = int(model.overrides.get("imgsz", 320))

    # 1. Đo Ultralytics mAP trên tập test
    val_metrics = model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=imgsz,
        device="cpu",
        workers=0,
        verbose=False,
    )
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    ap50_per_cls = val_metrics.box.ap50

    # 2. Đo tại đúng ngưỡng đã chốt trên val
    summary, errors = evaluate_on_test(model, conf_val, imgsz, test_img, test_lbl)

    # 3. Xuất ảnh lỗi (tối đa 5 ảnh rõ nhất theo mức độ đa dạng lỗi)
    for old in DOCS_DIR.glob("error_*.jpg"):
        old.unlink()
    errors.sort(key=lambda r: (-len(r["confused"]), -r["err_score"], r["image"]))

    # Chọn đại diện các loại lỗi khác nhau nếu có đủ (nhầm lớp, bỏ sót, báo nhầm)
    selected_errors: list[dict] = []
    seen_names: set[str] = set()
    for predicate in [
        lambda r: len(r["confused"]) > 0,
        lambda r: r["fn"] > 0 and r["gt_count"] > 1,
        lambda r: r["gt_count"] == 0 and r["fp"] > 0,
        lambda r: r["fp"] > 0,
        lambda r: r["fn"] > 0,
    ]:
        for r in errors:
            if r["image"] not in seen_names and predicate(r):
                selected_errors.append(r)
                seen_names.add(r["image"])
                break
        if len(selected_errors) >= 4:
            break
    for r in errors:
        if len(selected_errors) >= 4:
            break
        if r["image"] not in seen_names:
            selected_errors.append(r)
            seen_names.add(r["image"])

    for idx, rec in enumerate(selected_errors, start=1):
        draw_error_comparison(rec, DOCS_DIR / f"error_{idx}.jpg")

    # 4. Đối chiếu Zero-shot YOLOWorld trên cùng tập test (Mục 6)
    world_line = ""
    world_pt = RUNS_DIR / "yolov8s-worldv2.pt"
    world_conf_p = RUNS_DIR / "world_conf.txt"
    if world_pt.exists() and world_conf_p.exists():
        w_conf = float(world_conf_p.read_text(encoding="utf-8-sig").strip())
        world = YOLOWorld(str(world_pt))
        world.set_classes(["plastic bottle", "aluminum beverage can", "milk carton or juice box"])
        w_sum, _ = evaluate_on_test(world, w_conf, 640, test_img, test_lbl)
        world_line = (
            f"\n[Zero-shot Baseline YOLOWorld @ conf={w_conf:.2f}, imgsz=640]\n"
            f"  Precision = {w_sum['precision']:.3f}, Recall = {w_sum['recall']:.3f}, F1 = {w_sum['f1']:.3f}, "
            f"Count MAE = {w_sum['count_mae']:.3f}, Hard-Neg FP = {w_sum['hard_neg_fp_imgs']}/{w_sum['hard_neg_total']}, "
            f"CPU = {w_sum['ms_per_img']:.1f} ms/img\n"
        )

    lines = [
        "=== SMART-SORT VISION: HELD-OUT TEST EVALUATION ===",
        f"Weights: models/final.pt | imgsz={imgsz} | locked val threshold conf={conf_val:.2f}",
        f"Test set: {summary['images']} unseen real photos ({summary['gt_boxes']} labeled items + {summary['hard_neg_total']} hard-negative photos without target items)",
        "",
        f"Kết quả test: mAP50 = {map50:.3f}, mAP50-95 = {map50_95:.3f}, F1 = {summary['f1']:.3f} (Precision = {summary['precision']:.3f}, Recall = {summary['recall']:.3f})",
        f"App Count MAE = {summary['count_mae']:.3f} items/image | TP={summary['tp']} FP={summary['fp']} FN={summary['fn']}",
        f"Hard-negative false alarms = {summary['hard_neg_fp_imgs']}/{summary['hard_neg_total']} images",
        f"CPU Inference Latency = {summary['ms_per_img']:.1f} ms/image",
        f"Target set before testing: F1 >= {TARGET_F1:.2f} -> {'PASS' if summary['f1'] >= TARGET_F1 else 'NOT MET'}; "
        f"Count MAE <= {TARGET_COUNT_MAE:.2f} -> {'PASS' if summary['count_mae'] <= TARGET_COUNT_MAE else 'NOT MET'}",
        "",
        "Per-class breakdown at locked threshold:",
    ]
    for cid, cname in CLASS_NAMES.items():
        st = summary["cls_stats"][cid]
        cp = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 0.0
        cr = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 0.0
        ap50_c = float(ap50_per_cls[cid]) if cid < len(ap50_per_cls) else 0.0
        lines.append(f"  - {cname:10s}: AP50={ap50_c:.3f} | P={cp:.3f} R={cr:.3f} (TP={st['tp']}, FP={st['fp']}, FN={st['fn']})")

    # Phân tích lỗi: vật bị tính là bỏ sót do gán nhầm lớp (có box khác lớp IoU >= 0.5) hay do không thấy
    wrong_class = sum(
        any(box_iou_xyxy(g[1:5], p[1:5]) >= 0.5 for p in r["img_fps"]) for r in errors for g in r["img_fns"]
    )
    lines.append("")
    lines.append(
        f"Missed items: {summary['fn']} = {wrong_class} localized but wrong class (IoU >= 0.5) "
        f"+ {summary['fn'] - wrong_class} not localized"
    )
    lines.append(f"Total test images with >=1 error: {len(errors)}/{summary['images']}")
    for idx, r in enumerate(selected_errors, start=1):
        lines.append(
            f"  [docs/error_{idx}.jpg] {r['image']} | GT={r['gt_count']}, Pred={r['pred_count']}, FP={r['fp']}, FN={r['fn']}, confused="
            + (", ".join(f"{g}->{p} {c:.2f}" for g, p, c in r["confused"]) or "none")
        )
    if world_line:
        lines.append(world_line.strip())

    report_txt = "\n".join(lines) + "\n"
    (DOCS_DIR / "test-metrics.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)


if __name__ == "__main__":
    main()
