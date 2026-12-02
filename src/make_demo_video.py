"""Dựng video demo ngắn cho tab Video của app từ 3 ảnh trong tập test.

Đây là video mô phỏng (ảnh tĩnh + rung, zoom, đổi sáng, mờ chuyển động), không phải cảnh quay thật
và không dùng để báo số đo. Cảnh: thùng chỉ nhận chai nhựa, giữa chừng có một lon lọt vào.

    python src/make_demo_video.py   ->  docs/demo/input-video.mp4
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "dataset" / "images" / "test"
SCENES = [
    ("chai_nhua_kykywinks_72603641.jpg", 42),
    ("lon_nhom_dimitalen_155630545.jpg", 33),
    ("chai_nhua_corn_cheese_96953529.jpg", 33),
]
W, H, FPS = 640, 480, 12


def letterbox(img: np.ndarray) -> np.ndarray:
    s = min(W / img.shape[1], H / img.shape[0])
    small = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 110, np.uint8)
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def main() -> None:
    rng = np.random.default_rng(0)
    out = ROOT / "docs" / "demo" / "input-video.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for name, n in SCENES:
        base = letterbox(cv2.imread(str(TEST / name)))
        for i in range(n):
            zoom = 0.62 + 0.38 * i / n
            m = cv2.getRotationMatrix2D((W / 2, H / 2), rng.normal(0, 2.0), zoom)
            m[:, 2] += rng.normal(0, 5, 2)
            frame = cv2.warpAffine(base, m, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            frame = frame * rng.uniform(0.6, 1.2) + rng.normal(0, 4, frame.shape)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
            if rng.random() < 0.35:
                k = int(rng.integers(5, 14))
                frame = cv2.blur(frame, (k, 1))
            writer.write(frame)
    writer.release()
    print(f"{out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
