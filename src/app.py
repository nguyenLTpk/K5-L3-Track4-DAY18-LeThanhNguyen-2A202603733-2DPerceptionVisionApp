"""Web App FastAPI cho SmartSort Vision: kiểm đếm, tính điểm xanh, cảnh báo lẫn rác và lọc chống nhấp nháy video."""
from __future__ import annotations

import base64
import io
import math
import os
import sys
import tempfile
import time
from pathlib import Path

# Không để Ultralytics tự pip install khi người dùng tải lên tệp hỏng (phải đặt trước khi import)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_logic import (
    BIN_MODES,
    CLASS_NAMES,
    DISPLAY_NAMES,
    ITEM_SPECS,
    TemporalAlertFilter,
    keep_unique_boxes,
    summarize_detections,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = ROOT / "dataset" / "images" / "test"

COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "chai_nhua": (22, 163, 74),
    "lon_nhom": (37, 99, 235),
    "hop_giay": (234, 88, 12),
}


def load_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_model_and_conf() -> tuple[YOLO, float, int]:
    weights_path = MODELS_DIR / "final.pt"
    conf_path = MODELS_DIR / "conf.txt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Không tìm thấy weights tại {weights_path}. Hãy chạy src/train.py trước.")
    default_conf = float(conf_path.read_text(encoding="utf-8-sig").strip()) if conf_path.exists() else 0.35
    model = YOLO(str(weights_path))
    imgsz = int(model.overrides.get("imgsz", 320))
    # Làm nóng để thời gian xử lý của ảnh đầu tiên không gồm cả lúc khởi tạo model
    model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device="cpu", verbose=False)
    return model, default_conf, imgsz


app = FastAPI(title="SmartSort Vision · Lab N18")
_STATE: dict[str, object] = {}


def get_model() -> tuple[YOLO, float, int]:
    if "model" not in _STATE:
        m, c, s = load_model_and_conf()
        _STATE["model"] = m
        _STATE["default_conf"] = c
        _STATE["imgsz"] = s
    return _STATE["model"], _STATE["default_conf"], _STATE["imgsz"]  # type: ignore[return-value]


def annotate_image(img: Image.Image, boxes: list[dict], bin_mode: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = load_font(max(14, int(min(out.size) * 0.032)))
    allowed = BIN_MODES.get(bin_mode, BIN_MODES["all"])["allowed"]  # type: ignore[index]

    for b in boxes:
        cls_name = b["cls"]
        conf = b["conf"]
        x1, y1, x2, y2 = b["xyxy"]
        is_bad = bin_mode != "all" and cls_name not in allowed
        col = (220, 38, 38) if is_bad else COLORS_RGB.get(cls_name, (59, 130, 246))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        tag = f"{DISPLAY_NAMES.get(cls_name, cls_name)} {conf:.2f}"
        if is_bad:
            tag = f"! LẪN: {tag}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y1 - th - 6)
        draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 6], fill=col)
        draw.text((x1 + 5, ty + 2), tag, fill=(255, 255, 255), font=font)
    return out


def encode_jpg_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def detect(img: Image.Image, conf: float) -> list[dict]:
    """Chạy model và trả về mỗi vật một box, confidence giảm dần."""
    model, _, imgsz = get_model()
    res = model.predict(img, conf=conf, iou=0.5, imgsz=imgsz, device="cpu", verbose=False)[0]
    xyxy, confs, clss = res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()
    boxes = []
    for i in keep_unique_boxes(xyxy, confs):
        name = res.names[clss[i]]
        boxes.append({
            "cls": name,
            "display": DISPLAY_NAMES.get(name, name),
            "conf": round(confs[i], 3),
            "xyxy": [round(v, 1) for v in xyxy[i]],
        })
    return boxes


def run_single_inference(img: Image.Image, conf: float, bin_mode: str) -> dict:
    t0 = time.perf_counter()
    boxes = detect(img, conf)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    summary = summarize_detections([b["cls"] for b in boxes], bin_mode=bin_mode)
    annotated = annotate_image(img, boxes, bin_mode=bin_mode)
    return {
        "image_b64": encode_jpg_b64(annotated),
        "latency_ms": round(latency_ms, 1),
        "conf": conf,
        "boxes": boxes,
        "summary": {
            "counts": summary.counts,
            "total_items": summary.total_items,
            "green_points": summary.green_points,
            "estimated_grams": summary.estimated_grams,
            "bin_mode": summary.bin_mode,
            "contaminated": summary.contaminated,
            "contaminants": summary.contaminants,
            "status_title": summary.status_title,
            "recommendation": summary.recommendation,
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/config")
def api_config() -> dict:
    _, default_conf, imgsz = get_model()
    samples = []
    if SAMPLES_DIR.exists():
        # Chọn một vài ảnh mẫu đại diện cho từng nhóm (có nhãn và hard negative)
        all_samples = sorted(SAMPLES_DIR.glob("*.jpg"))
        picks = []
        for prefix in ("chai_nhua_", "lon_nhom_", "hop_giay_", "hard_negative_"):
            picks.extend([p.name for p in all_samples if p.name.startswith(prefix)][:3])
        samples = picks
    return {
        "default_conf": default_conf,
        "imgsz": imgsz,
        "classes": [
            {"id": c, "name": DISPLAY_NAMES[c], "points": ITEM_SPECS[c]["points"], "grams": ITEM_SPECS[c]["grams"]}
            for c in CLASS_NAMES
        ],
        "bin_modes": [{"id": k, "label": str(v["label"])} for k, v in BIN_MODES.items()],
        "samples": samples,
    }


@app.post("/api/predict")
async def api_predict(
    file: UploadFile | None = File(default=None),
    sample_name: str = Form(default=""),
    bin_mode: str = Form(default="all"),
    conf: float | None = Form(default=None),
) -> dict:
    _, default_conf, _ = get_model()
    used_conf = default_conf if conf is None else max(0.05, min(0.95, float(conf)))

    if file is not None and file.filename:
        raw = await file.read()
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Tệp tải lên không phải ảnh đọc được.") from exc
    elif sample_name:
        target = (SAMPLES_DIR / Path(sample_name).name).resolve()
        if not target.is_relative_to(SAMPLES_DIR.resolve()) or not target.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")
        img = ImageOps.exif_transpose(Image.open(target)).convert("RGB")
    else:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ảnh hoặc ảnh mẫu.")

    if max(img.size) > 960:
        img.thumbnail((960, 960), Image.Resampling.LANCZOS)
    return run_single_inference(img, conf=used_conf, bin_mode=bin_mode)


@app.post("/api/predict-video")
async def api_predict_video(
    file: UploadFile = File(...),
    bin_mode: str = Form(default="chai_nhua"),
    conf: float | None = Form(default=None),
    on_frames: int = Form(default=3),
    off_frames: int = Form(default=5),
) -> dict:
    _, default_conf, _ = get_model()
    used_conf = default_conf if conf is None else max(0.05, min(0.95, float(conf)))
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    raw = await file.read()

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(tmp_fd)
    try:
        Path(tmp_path).write_bytes(raw)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            cap.release()
            raise HTTPException(status_code=400, detail="Không đọc được tệp video.")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, math.ceil(total_frames / 36))  # làm tròn lên để lấy mẫu hết chiều dài video

        filt = TemporalAlertFilter(on_frames=max(1, on_frames), off_frames=max(1, off_frames))
        timeline = []
        preview_frames = []
        idx = 0
        raw_alert_frames = 0
        smooth_alert_frames = 0
        flips_raw = 0
        flips_smooth = 0
        prev_raw = False
        prev_smooth = False

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % step == 0 and len(timeline) < 36:
                img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                if max(img.size) > 720:
                    img.thumbnail((720, 720), Image.Resampling.LANCZOS)
                boxes = detect(img, used_conf)
                summary = summarize_detections([b["cls"] for b in boxes], bin_mode=bin_mode)
                raw_seen = summary.contaminated if bin_mode != "all" else (summary.total_items > 0)
                smooth_alert = filt.update(raw_seen)

                if len(timeline) > 0:
                    if raw_seen != prev_raw:
                        flips_raw += 1
                    if smooth_alert != prev_smooth:
                        flips_smooth += 1
                prev_raw, prev_smooth = raw_seen, smooth_alert
                raw_alert_frames += int(raw_seen)
                smooth_alert_frames += int(smooth_alert)

                timeline.append({
                    "frame": idx,
                    "raw_seen": raw_seen,
                    "smooth_alert": smooth_alert,
                    "counts": summary.counts,
                    "total": summary.total_items,
                })
                ann = annotate_image(img, boxes, bin_mode=bin_mode)
                ann.thumbnail((420, 420), Image.Resampling.LANCZOS)
                preview_frames.append({"frame": idx, "smooth_alert": smooth_alert, "image_b64": encode_jpg_b64(ann)})
            idx += 1
        cap.release()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # Chọn 6 frame rải đều để xem được cả lúc cảnh báo bật lẫn tắt
    n = len(preview_frames)
    picks = sorted({round(i * (n - 1) / 5) for i in range(6)}) if n else []
    return {
        "frames_analyzed": len(timeline),
        "flips_raw": flips_raw,
        "flips_smooth": flips_smooth,
        "raw_alert_frames": raw_alert_frames,
        "smooth_alert_frames": smooth_alert_frames,
        "timeline": timeline,
        "preview_frames": [preview_frames[i] for i in picks],
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
