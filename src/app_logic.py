"""Logic xử lý nghiệp vụ cho SmartSort Vision (đếm, tính điểm xanh, cảnh báo lẫn rác, lọc chống nhấp nháy)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

CLASS_NAMES: tuple[str, ...] = ("chai_nhua", "lon_nhom", "hop_giay")

DISPLAY_NAMES: dict[str, str] = {
    "chai_nhua": "Chai nhựa (PET)",
    "lon_nhom": "Lon nhôm",
    "hop_giay": "Hộp giấy (Carton)",
}

# Điểm thưởng tái chế & khối lượng ước tính trung bình mỗi vật (gram)
ITEM_SPECS: dict[str, dict[str, int]] = {
    "chai_nhua": {"points": 10, "grams": 24},
    "lon_nhom": {"points": 15, "grams": 15},
    "hop_giay": {"points": 8, "grams": 22},
}

BIN_MODES: dict[str, dict[str, object]] = {
    "all": {"label": "Kiểm kê tổng hợp (tất cả loại)", "allowed": set(CLASS_NAMES)},
    "chai_nhua": {"label": "Thùng chuyên biệt: Chai nhựa", "allowed": {"chai_nhua"}},
    "lon_nhom": {"label": "Thùng chuyên biệt: Lon nhôm", "allowed": {"lon_nhom"}},
    "hop_giay": {"label": "Thùng chuyên biệt: Hộp giấy", "allowed": {"hop_giay"}},
}


# Hai box chồng nhau quá mức này được coi là cùng một vật (chốt trên val)
DUPLICATE_IOU = 0.6


def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def keep_unique_boxes(boxes: Sequence[Sequence[float]], confs: Sequence[float], iou: float = DUPLICATE_IOU) -> list[int]:
    """Giữ một box cho mỗi vật, không phân biệt lớp; trả về chỉ số, confidence giảm dần.

    yolo26 không chạy NMS nên một vật có thể nhận hai nhãn (vừa chai vừa hộp) và bị đếm hai lần.
    """
    kept: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: -confs[k]):
        if all(box_iou_xyxy(tuple(boxes[i]), tuple(boxes[j])) < iou for j in kept):
            kept.append(i)
    return kept


@dataclass
class TemporalAlertFilter:
    """Bộ lọc chống nhấp nháy cảnh báo trên video/webcam (N frame liên tiếp bật, M frame liên tiếp tắt)."""

    on_frames: int = 3
    off_frames: int = 5
    on_run: int = 0
    off_run: int = 0
    alert: bool = False

    def update(self, seen: bool) -> bool:
        self.on_run = self.on_run + 1 if seen else 0
        self.off_run = 0 if seen else self.off_run + 1
        if self.on_run >= self.on_frames:
            self.alert = True
        if self.off_run >= self.off_frames:
            self.alert = False
        return self.alert

    def reset(self) -> None:
        self.on_run = 0
        self.off_run = 0
        self.alert = False


@dataclass
class DetectionSummary:
    counts: dict[str, int] = field(default_factory=dict)
    total_items: int = 0
    green_points: int = 0
    estimated_grams: int = 0
    bin_mode: str = "all"
    contaminated: bool = False
    contaminants: dict[str, int] = field(default_factory=dict)
    status_title: str = ""
    recommendation: str = ""


def summarize_detections(detected_classes: Iterable[str], bin_mode: str = "all") -> DetectionSummary:
    if bin_mode not in BIN_MODES:
        bin_mode = "all"
    counts = {cls: 0 for cls in CLASS_NAMES}
    for cls in detected_classes:
        if cls in counts:
            counts[cls] += 1

    total = sum(counts.values())
    allowed: set[str] = BIN_MODES[bin_mode]["allowed"]  # type: ignore[assignment]
    # Chỉ vật bỏ đúng thùng mới được cộng điểm; khối lượng tính cho mọi vật trong khay
    points = sum(counts[c] * ITEM_SPECS[c]["points"] for c in CLASS_NAMES if c in allowed)
    grams = sum(counts[c] * ITEM_SPECS[c]["grams"] for c in CLASS_NAMES)

    contaminants = {c: n for c, n in counts.items() if n > 0 and c not in allowed}
    contaminated = len(contaminants) > 0

    if total == 0:
        status = "Không phát hiện rác tái chế"
        rec = "Khay trống hoặc chỉ chứa vật không thuộc 3 nhóm tái chế (ví dụ chai thủy tinh)."
    elif bin_mode == "all":
        dominant = max(CLASS_NAMES, key=lambda c: counts[c])
        nonzero = [c for c in CLASS_NAMES if counts[c] > 0]
        if len(nonzero) == 1:
            status = f"Phát hiện {total} {DISPLAY_NAMES[dominant]}"
            rec = f"Đưa toàn bộ vào {BIN_MODES[dominant]['label']} (+{points} điểm xanh)."
        else:
            status = f"Khay hỗn hợp ({total} vật tái chế)"
            parts = [f"{counts[c]} {DISPLAY_NAMES[c]}" for c in nonzero]
            rec = "Cần tách riêng trước khi bỏ thùng: " + ", ".join(parts) + "."
    else:
        target_name = DISPLAY_NAMES[bin_mode]
        if contaminated:
            bad_parts = [f"{n} {DISPLAY_NAMES[c]}" for c, n in contaminants.items()]
            status = "CẢNH BÁO LẪN RÁC KHÁC LOẠI"
            rec = f"Thùng chỉ nhận {target_name}, phát hiện lẫn: {', '.join(bad_parts)}. Vui lòng loại bỏ trước khi thu gom."
        else:
            status = f"Hợp lệ cho thùng {target_name}"
            rec = f"Tất cả {total} vật đều đúng loại (+{points} điểm xanh, ~{grams}g)."

    return DetectionSummary(
        counts=counts,
        total_items=total,
        green_points=points,
        estimated_grams=grams,
        bin_mode=bin_mode,
        contaminated=contaminated,
        contaminants=contaminants,
        status_title=status,
        recommendation=rec,
    )
