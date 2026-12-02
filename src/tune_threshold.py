"""Quét ngưỡng confidence trên tập validation để chốt models/conf.txt.

Thêm --zero-shot để tải YOLO-World và chốt ngưỡng cho baseline zero-shot trên cùng val.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from ultralytics import YOLO, YOLOWorld

from app_logic import box_iou_xyxy, keep_unique_boxes

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
RUNS_DIR = ROOT / "runs"


def load_gt_xyxy(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        boxes.append((cid, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return boxes


def eval_predictions_at_conf(
    cached_preds: list[tuple[list[tuple[int, float, float, float, float, float]], list[tuple[int, float, float, float, float]]]],
    conf_thresh: float,
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    tp = fp = fn = 0
    count_abs_err = 0
    for preds, gts in cached_preds:
        kept = [p for p in preds if p[5] >= conf_thresh]
        kept.sort(key=lambda x: -x[5])
        count_abs_err += abs(len(kept) - len(gts))

        matched_gt: set[int] = set()
        for p_cid, px1, py1, px2, py2, _ in kept:
            best_iou = 0.0
            best_gi = -1
            for gi, (g_cid, gx1, gy1, gx2, gy2) in enumerate(gts):
                if gi in matched_gt or g_cid != p_cid:
                    continue
                iou = box_iou_xyxy((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mae = count_abs_err / len(cached_preds) if cached_preds else 0.0
    return {
        "conf": conf_thresh,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "count_mae": round(mae, 4),
    }


def pick_threshold(sweep: list[dict[str, float]]) -> dict[str, float]:
    """Trong các ngưỡng có F1 kém đỉnh không quá 0.02, lấy ngưỡng đếm sai ít nhất (hoà thì lấy F1 cao hơn).

    Val chỉ có 33 vật nên chênh 0.02 F1 là nhiễu, còn app dùng để đếm nên ưu tiên sai số đếm.
    """
    top = max(r["f1"] for r in sweep)
    return min((r for r in sweep if r["f1"] >= top - 0.02), key=lambda r: (r["count_mae"], -r["f1"]))


def collect_preds(model, img_dir: Path, lbl_dir: Path, imgsz: int) -> list[tuple[list, list]]:
    cached = []
    for img_p in sorted(img_dir.glob("*.jpg")):
        gts = load_gt_xyxy(lbl_dir / f"{img_p.stem}.txt")
        res = model.predict(str(img_p), conf=0.05, iou=0.5, imgsz=imgsz, device="cpu", verbose=False)[0]
        preds = []
        for b in res.boxes:
            cid = int(b.cls.item())
            x, y, w, h = b.xywhn[0].tolist()
            preds.append((cid, x - w / 2, y - h / 2, x + w / 2, y + h / 2, float(b.conf.item())))
        keep = keep_unique_boxes([p[1:5] for p in preds], [p[5] for p in preds])
        cached.append(([preds[i] for i in keep], gts))
    return cached


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(exist_ok=True)

    val_img = DS_DIR / "images" / "val"
    val_lbl = DS_DIR / "labels" / "val"

    final_pt = MODELS_DIR / "final.pt"
    model = YOLO(str(final_pt))
    imgsz = int(model.overrides.get("imgsz", 320))
    cached = collect_preds(model, val_img, val_lbl, imgsz=imgsz)

    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    sweep = [eval_predictions_at_conf(cached, t) for t in thresholds]

    with (DOCS_DIR / "val-threshold-sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(sweep[0].keys()))
        wtr.writeheader()
        wtr.writerows(sweep)

    best = pick_threshold(sweep)
    (MODELS_DIR / "conf.txt").write_text(f"{best['conf']:.2f}\n", encoding="utf-8")
    print("Validation threshold sweep (fine-tuned yolo26n):")
    for r in sweep:
        mark = " <-- SELECTED" if r["conf"] == best["conf"] else ""
        print(f"  conf={r['conf']:.2f} | P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} | MAE={r['count_mae']:.3f} (TP={r['tp']} FP={r['fp']} FN={r['fn']}){mark}")

    # Chốt ngưỡng cho zero-shot baseline trên cùng val (nếu đã có trọng số hoặc yêu cầu --zero-shot)
    world_pt = RUNS_DIR / "yolov8s-worldv2.pt"
    if world_pt.exists() or "--zero-shot" in sys.argv:
        world = YOLOWorld(str(world_pt))
        world.set_classes(["plastic bottle", "aluminum beverage can", "milk carton or juice box"])
        w_cached = collect_preds(world, val_img, val_lbl, imgsz=640)
        w_sweep = [eval_predictions_at_conf(w_cached, t) for t in thresholds]
        w_best = pick_threshold(w_sweep)
        with (DOCS_DIR / "val-threshold-sweep-zeroshot.csv").open("w", newline="", encoding="utf-8") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(w_sweep[0].keys()))
            wtr.writeheader()
            wtr.writerows(w_sweep)
        (RUNS_DIR / "world_conf.txt").write_text(f"{w_best['conf']:.2f}\n", encoding="utf-8")
        print(f"\nZero-shot YOLOWorld best on VAL: conf={w_best['conf']:.2f} | P={w_best['precision']:.3f} R={w_best['recall']:.3f} F1={w_best['f1']:.3f} | MAE={w_best['count_mae']:.3f}")


if __name__ == "__main__":
    main()
