"""資料進來｜回補的季度範圍頭尾都算，也會正確跨年；格式不對或起點晚於終點時拒絕。"""
from __future__ import annotations

import unittest

from scripts.backfill_lvr_sales import iter_seasons


class BackfillSeasonTests(unittest.TestCase):
    def test_iter_seasons_is_inclusive_and_rolls_year(self):
        self.assertEqual(
            list(iter_seasons("112S3", "113S2")),
            ["112S3", "112S4", "113S1", "113S2"],
        )

    def test_rejects_invalid_or_reverse_range(self):
        with self.assertRaises(ValueError):
            list(iter_seasons("112Q1", "112S2"))
        with self.assertRaisesRegex(ValueError, "must not be later"):
            list(iter_seasons("113S1", "112S4"))


if __name__ == "__main__":
    unittest.main()
