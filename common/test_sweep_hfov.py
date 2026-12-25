"""The sweep planner must use the camera's lens angle when --hfov is not given."""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pi_scripts"))
sys.path.insert(0, os.path.join(ROOT, "common"))

import remote_cmd_codec as rc  # noqa: E402
from kml_coverage import FALLBACK_HFOV_DEG, compute_auto_spacing_m, default_hfov_deg  # noqa: E402

# fx = 640 on a 1280 px wide image is exactly 90 degrees
CALIBRATION = "image_width: 1280\nK: [[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]]\n"


def make_geo_dir(root, calibration_file, write_calibration=True):
    os.makedirs(os.path.join(root, "config"))
    with open(os.path.join(root, "config", "scout_config.yaml"), "w") as f:
        f.write(f"camera:\n  width: 1280\n  hfov_deg: 70.0\n  calibration_file: {calibration_file}\n")
    if write_calibration:
        with open(os.path.join(root, "cal.yaml"), "w") as f:
            f.write(CALIBRATION)
    return root


class TestSweepHfov(unittest.TestCase):
    def test_calibration_file_comes_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            hfov, source = default_hfov_deg(make_geo_dir(tmp, "cal.yaml"))
        self.assertAlmostEqual(hfov, 90.0)
        self.assertEqual(source, "cal.yaml")

    def test_config_value_without_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = default_hfov_deg(make_geo_dir(tmp, "null", write_calibration=False))
        self.assertEqual(result, (70.0, "scout_config.yaml"))

    def test_fallback_when_nothing_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(default_hfov_deg(tmp), (FALLBACK_HFOV_DEG, "fallback"))

    def test_repo_camera_is_picked_up(self):
        hfov, source = default_hfov_deg()
        self.assertEqual(source, "camera_calibration.yaml")
        self.assertEqual(compute_auto_spacing_m(20.0), compute_auto_spacing_m(20.0, hfov_deg=hfov))

    def test_explicit_hfov_still_wins(self):
        self.assertLess(compute_auto_spacing_m(10.0, hfov_deg=50.0), compute_auto_spacing_m(10.0, hfov_deg=90.0))

    def test_launcher_defaults_do_not_force_an_hfov(self):
        for spec in (rc.SCOUT_SWEEP_FLAG_SPEC, rc.PAYLOAD_DELIVERY_FLAG_SPEC):
            default = next(item[3] for item in spec if item[0] == "--hfov")
            self.assertEqual(rc.build_flag_args(spec, {"--hfov": default}), [])


if __name__ == "__main__":
    unittest.main()
