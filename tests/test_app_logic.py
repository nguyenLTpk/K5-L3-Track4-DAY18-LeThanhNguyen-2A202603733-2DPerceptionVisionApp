import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app_logic import TemporalAlertFilter, keep_unique_boxes, summarize_detections


class AppLogicTests(unittest.TestCase):
    def test_mixed_inventory_summary(self):
        summary = summarize_detections(["chai_nhua", "chai_nhua", "lon_nhom", "hop_giay"], bin_mode="all")
        self.assertEqual(summary.total_items, 4)
        self.assertEqual(summary.counts["chai_nhua"], 2)
        self.assertEqual(summary.counts["lon_nhom"], 1)
        self.assertEqual(summary.counts["hop_giay"], 1)
        self.assertEqual(summary.green_points, 2 * 10 + 15 + 8)
        self.assertEqual(summary.estimated_grams, 2 * 24 + 15 + 22)
        self.assertFalse(summary.contaminated)

    def test_bin_contamination_alert(self):
        clean = summarize_detections(["chai_nhua", "chai_nhua"], bin_mode="chai_nhua")
        self.assertFalse(clean.contaminated)
        dirty = summarize_detections(["chai_nhua", "lon_nhom"], bin_mode="chai_nhua")
        self.assertTrue(dirty.contaminated)
        self.assertEqual(dirty.contaminants, {"lon_nhom": 1})
        self.assertEqual(dirty.green_points, 10)  # lon bỏ nhầm thùng không được cộng điểm

    def test_one_object_is_counted_once(self):
        boxes = [(0, 0, 10, 20), (0, 0, 10, 19), (30, 0, 40, 20)]
        self.assertEqual(keep_unique_boxes(boxes, [0.4, 0.9, 0.6]), [1, 2])
        self.assertEqual(keep_unique_boxes([], []), [])

    def test_temporal_anti_flicker_filter(self):
        filt = TemporalAlertFilter(on_frames=3, off_frames=5)
        # 2 frames of noise should NOT trigger alert
        self.assertFalse(filt.update(True))
        self.assertFalse(filt.update(True))
        self.assertFalse(filt.update(False))
        # 3 consecutive positive frames trigger alert
        self.assertFalse(filt.update(True))
        self.assertFalse(filt.update(True))
        self.assertTrue(filt.update(True))
        # 2 missed frames keep alert steady
        self.assertTrue(filt.update(False))
        self.assertTrue(filt.update(False))
        self.assertTrue(filt.update(True))
        # 5 consecutive negative frames clear alert
        for _ in range(4):
            self.assertTrue(filt.update(False))
        self.assertFalse(filt.update(False))


if __name__ == "__main__":
    unittest.main()
