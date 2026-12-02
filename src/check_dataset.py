"""Kiểm dữ liệu trước khi train: khớp manifest, nhãn hợp lệ, không rò rỉ nguồn giữa các tập.

Cách dùng: python src/check_dataset.py   (chỉ dùng thư viện chuẩn, thoát mã 1 nếu có lỗi)
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "chai_nhua", 1: "lon_nhom", 2: "hop_giay"}
SPLITS = ("train", "val", "test")
NEAR_DUP_BITS = 6


def main() -> int:
    with (ROOT / "docs" / "data_manifest.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["image_id"]: r for r in rows}
    problems: list[str] = []
    on_disk: set[str] = set()

    for split in SPLITS:
        boxes: Counter[int] = Counter()
        images = sorted((ROOT / "dataset" / "images" / split).glob("*.jpg"))
        empty = 0
        for img in images:
            on_disk.add(img.name)
            lbl = ROOT / "dataset" / "labels" / split / f"{img.stem}.txt"
            lines = [l.split() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl.exists() else []
            if not lbl.exists():
                problems.append(f"thiếu file nhãn: {split}/{img.name}")
            for parts in lines:
                values = list(map(float, parts[1:]))
                if len(values) != 4 or int(parts[0]) not in NAMES or not all(0 <= v <= 1 for v in values):
                    problems.append(f"nhãn không hợp lệ: {split}/{img.name}: {parts}")
                boxes[int(parts[0])] += 1
            empty += not lines
            row = by_id.get(img.name)
            if row is None or row["split"] != split:
                problems.append(f"không khớp manifest: {split}/{img.name}")
            elif int(row["verified_boxes"]) != len(lines):
                problems.append(f"số box khác manifest: {split}/{img.name}")
        real = [r for r in rows if r["split"] == split and r["source_type"] != "self_synthetic"]
        detail = ", ".join(f"{NAMES[c]}={boxes[c]}" for c in NAMES)
        print(f"{split:5s}: {len(images):3d} ảnh ({len(real)} ảnh thật, {len({r['author_key'] for r in real})} tác giả, "
              f"{empty} ảnh không có vật) | {sum(boxes.values())} box: {detail}")

    problems += [f"có trong manifest nhưng thiếu ảnh: {i}" for i in by_id if i not in on_disk]

    author_splits: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        author_splits[r["author_key"]].add(r["split"])
    leaks = {a: s for a, s in author_splits.items() if len(s) > 1}
    problems += [f"tác giả {a} nằm ở nhiều tập: {sorted(s)}" for a, s in leaks.items()]

    hashed = [r for r in rows if r["dhash"]]
    dups = [
        (a["image_id"], b["image_id"])
        for i, a in enumerate(hashed) for b in hashed[i + 1:]
        if a["split"] != b["split"] and (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= NEAR_DUP_BITS
    ]
    problems += [f"ảnh gần trùng khác tập: {a} ~ {b}" for a, b in dups]

    print(f"Tác giả nằm ở nhiều tập: {len(leaks)} | cặp ảnh gần trùng khác tập (dHash <= {NEAR_DUP_BITS}): {len(dups)}")
    for p in problems:
        print("LỖI ", p)
    print("DỮ LIỆU ĐẠT" if not problems else f"CÓ {len(problems)} LỖI")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
