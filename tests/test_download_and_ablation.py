"""
tests/test_download_and_ablation.py

Test Suite 4: CHB-MIT Download Infrastructure & Ablation Stream Normalizer:
  - Background recording parsing and disk space checking
  - chb21 subject identity mapping to chb01
  - OnlineNormalizer channel reset behavior
  - Delay calculation with real window timestamps
"""

import unittest
from unittest.mock import patch
import io
import urllib.parse
import numpy as np
import sys
import os

sys.path.append("data_pipeline")
sys.path.append("optimization")

from download_chbmit import check_disk_space
from download_seizeit2 import list_s3_files
from features import OnlineNormalizer
from eval_utils import evaluate_events


class _DummyHTTPResponse:
    def __init__(self, payload_bytes):
        self._buf = io.BytesIO(payload_bytes)

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestDownloadAndAblation(unittest.TestCase):

    def test_disk_space_check(self):
        # Current directory should have > 10 MB free
        free_mb = check_disk_space(".", min_free_mb=10)
        self.assertTrue(free_mb >= 10)

    def test_online_normalizer_reset(self):
        mean0 = np.zeros((5, 4), dtype=np.float32)
        std0 = np.ones((5, 4), dtype=np.float32)
        norm = OnlineNormalizer(mean0, std0, alpha=0.1, warm=5)

        # Update normalizer with non-zero window
        raw_win = np.full((5, 4), 10.0, dtype=np.float32)
        norm(raw_win)
        norm.update(is_normal=True)
        self.assertTrue(norm.n > 0)

        # Reset for new channel
        norm.reset(mean0, std0)
        self.assertEqual(norm.n, 0)
        self.assertIsNone(norm.f)
        np.testing.assert_array_equal(norm.m, mean0)

    def test_delay_metric_real_stride(self):
        # 1-second stride: seizure at t=1467s to 1494s
        seizure_intervals = [(1467.0, 1494.0)]
        # Alarm declared at t=1473.0s (6 seconds after onset)
        alarm_times = [1473.0]

        ev = evaluate_events(alarm_times, seizure_intervals, total_duration_sec=3600.0)
        self.assertEqual(ev["seizures_caught"], 1)
        self.assertEqual(len(ev["delays"]), 1)
        self.assertAlmostEqual(ev["delays"][0], 6.0, places=1)
        self.assertAlmostEqual(ev["median_delay"], 6.0, places=1)
        self.assertEqual(ev["false_alarm_events"], 0)

    def test_list_s3_files_pagination_mocked(self):
        # Build two paginated S3 XML responses totaling 1,205 keys (>1,000 limit)
        page1_contents = "".join(
            f"<Contents><Key>ds005873/sub-{i:04d}/ses-01/eeg/file+{i}.edf</Key><Size>{1000 + i}</Size></Contents>"
            for i in range(1000)
        )
        next_marker_raw = "ds005873/sub-0999/ses-01/eeg/file+999.edf"
        xml_page1 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            "<IsTruncated>true</IsTruncated>"
            f"<NextMarker>{next_marker_raw}</NextMarker>"
            f"{page1_contents}"
            "</ListBucketResult>"
        ).encode("utf-8")

        page2_contents = "".join(
            f"<Contents><Key>ds005873/sub-{i:04d}/ses-01/eeg/file_{i}.edf</Key><Size>{1000 + i}</Size></Contents>"
            for i in range(1000, 1205)
        )
        xml_page2 = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            "<IsTruncated>false</IsTruncated>"
            f"{page2_contents}"
            "</ListBucketResult>"
        ).encode("utf-8")

        requested_urls = []

        def fake_urlopen(req, timeout=30):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            requested_urls.append(url)
            if len(requested_urls) == 1:
                return _DummyHTTPResponse(xml_page1)
            return _DummyHTTPResponse(xml_page2)

        with patch("download_seizeit2.urllib.request.urlopen", side_effect=fake_urlopen):
            res = list_s3_files("ds005873/")

        self.assertEqual(len(res), 1205)
        self.assertEqual(len(requested_urls), 2)
        self.assertIn(f"marker={urllib.parse.quote(next_marker_raw, safe='')}", requested_urls[1])
        self.assertEqual(res[0][0], "ds005873/sub-0000/ses-01/eeg/file+0.edf")
        self.assertEqual(res[-1][0], "ds005873/sub-1204/ses-01/eeg/file_1204.edf")


if __name__ == "__main__":
    unittest.main()
