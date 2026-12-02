"""Huấn luyện mô hình yolo26n cho SmartSort Recycling và chạy thử nghiệm đối chứng trên val.

Cách dùng:
    python src/train.py --mode all                      # so sánh các cấu hình trên val, xuất model tốt nhất
    python src/train.py --mode final --tag plus_synth   # chỉ train lại một cấu hình rồi xuất model
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"
RUNS_TRAIN = ROOT / "runs" / "train"


# tag -> (dữ liệu, imgsz, số lớp đầu bị đóng băng)
CONFIGS: dict[str, tuple[str, int, int]] = {
    "base_real": ("real", 320, 0),
    "plus_synth": ("full", 320, 0),
    "plus_synth_freeze": ("full", 320, 10),
    "fast_192": ("full", 192, 0),
}


def write_real_only_yaml() -> Path:
    """Sinh data yaml chỉ gồm ảnh train thật (bỏ synth_*), val/test giữ nguyên."""
    ds = ROOT / "dataset"
    names = sorted(p for p in (ds / "images" / "train").glob("*.jpg") if not p.name.startswith("synth_"))
    list_file = ROOT / "runs" / "train_real.txt"
    list_file.parent.mkdir(parents=True, exist_ok=True)
    list_file.write_text("\n".join(p.as_posix() for p in names) + "\n", encoding="utf-8")
    out = ROOT / "runs" / "data_real_only.yaml"
    out.write_text(
        f"path: {ds.as_posix()}\ntrain: {list_file.as_posix()}\nval: images/val\ntest: images/test\n"
        "names:\n  0: chai_nhua\n  1: lon_nhom\n  2: hop_giay\n",
        encoding="utf-8",
    )
    return out


def benchmark_cpu_ms(weights_path: Path, val_dir: Path, imgsz: int) -> float:
    model = YOLO(str(weights_path))
    imgs = sorted(val_dir.glob("*.jpg"))[:20]
    if not imgs:
        return 0.0
    # Warm-up
    model.predict(str(imgs[0]), imgsz=imgsz, device="cpu", verbose=False)
    t0 = time.perf_counter()
    for p in imgs:
        model.predict(str(p), imgsz=imgsz, device="cpu", verbose=False)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return elapsed / len(imgs)


def run_experiment(tag: str, epochs: int, batch: int = 8, seed: int = 0) -> dict[str, object]:
    data_kind, imgsz, freeze = CONFIGS[tag]
    data_yaml = write_real_only_yaml() if data_kind == "real" else ROOT / "dataset" / "data.yaml"
    print(f"\n=== Training [{tag}] | data={data_yaml.name} | imgsz={imgsz} | freeze={freeze} | epochs={epochs} ===")
    model = YOLO(str(ROOT / "yolo26n.pt"))
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        seed=seed,
        patience=15,
        freeze=freeze or None,
        project=str(RUNS_TRAIN.resolve()),
        name=tag,
        exist_ok=True,
        verbose=False,
    )
    train_sec = time.perf_counter() - t0
    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"

    # Đánh giá chính xác trên tập val bằng best.pt
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(data=str(data_yaml.resolve()), split="val", imgsz=imgsz, device="cpu", workers=0, verbose=False)
    ms_per_img = benchmark_cpu_ms(best_pt, ROOT / "dataset" / "images" / "val", imgsz)

    row = {
        "tag": tag,
        "data": data_yaml.name,
        "imgsz": imgsz,
        "freeze": freeze,
        "epochs": epochs,
        "train_sec": round(train_sec, 1),
        "val_precision": round(float(val_res.box.mp), 4),
        "val_recall": round(float(val_res.box.mr), 4),
        "val_mAP50": round(float(val_res.box.map50), 4),
        "val_mAP50_95": round(float(val_res.box.map), 4),
        "cpu_ms_per_img": round(ms_per_img, 1),
        "save_dir": str(save_dir),
        "best_pt": str(best_pt),
    }
    print(f"  -> val mAP50={row['val_mAP50']}, P={row['val_precision']}, R={row['val_recall']}, {row['cpu_ms_per_img']} ms/img")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["all", "final"], default="all")
    parser.add_argument("--tag", choices=list(CONFIGS), default="plus_synth")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_TRAIN.mkdir(parents=True, exist_ok=True)

    if args.mode == "final":
        res = run_experiment(args.tag, args.epochs)
        shutil.copy2(res["best_pt"], MODELS_DIR / "final.pt")
        shutil.copy2(Path(str(res["save_dir"])) / "results.csv", DOCS_DIR / "train-log.csv")
        print(f"Exported models/final.pt and docs/train-log.csv from [{res['tag']}].")
        return

    results = [run_experiment(tag, args.epochs) for tag in CONFIGS]
    for r in results:
        shutil.copy2(Path(str(r["save_dir"])) / "results.csv", DOCS_DIR / f"train-log-{r['tag']}.csv")

    # Lưu bảng đối chứng Mục 6
    ablation_csv = DOCS_DIR / "ablation_val.csv"
    keys = ["tag", "data", "imgsz", "freeze", "epochs", "train_sec", "val_precision", "val_recall", "val_mAP50", "val_mAP50_95", "cpu_ms_per_img"]
    with ablation_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in keys})

    # Chọn mô hình tốt nhất dựa trên val_mAP50 (ưu tiên cấu hình nhẹ nếu ngang bằng)
    best = max(results, key=lambda r: (r["val_mAP50"], -r["cpu_ms_per_img"]))
    shutil.copy2(best["best_pt"], MODELS_DIR / "final.pt")
    shutil.copy2(Path(str(best["save_dir"])) / "results.csv", DOCS_DIR / "train-log.csv")
    print(f"\nSelected best model on VAL: {best['tag']} (val_mAP50={best['val_mAP50']}, {best['cpu_ms_per_img']} ms/img)")
    print(f"Copied weights -> {MODELS_DIR / 'final.pt'} ({(MODELS_DIR / 'final.pt').stat().st_size / 1e6:.2f} MB)")
    print(f"Copied log     -> {DOCS_DIR / 'train-log.csv'}")


if __name__ == "__main__":
    main()
