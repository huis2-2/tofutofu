import os

import numpy as np

from autorace_lane.ground import GroundModel, estimate_pitch_trim

CALIB = os.path.join(os.path.dirname(__file__), '..', 'config', 'camera_calib.yaml')


def _samples(true_trim, n=15, width=0.52, rng=np.random.default_rng(0)):
    """실제로 true_trim 만큼 숙인 카메라로 본 직선 차선 → 왜곡 보정 픽셀 (mask_boundary_uv 와 같은 형식)."""
    real = GroundModel(calib_file=CALIB, pitch_trim_deg=true_trim)
    out = []
    for _ in range(n):
        x = np.linspace(0.4, 1.2, 120)
        y0 = rng.normal(0.0, 0.03)
        pts = np.vstack([np.column_stack([x, y0 + width / 2 + rng.normal(0, 0.005, x.size)]),
                         np.column_stack([x, y0 - width / 2 + rng.normal(0, 0.005, x.size)])])
        out.append(real.ground_to_image(pts))
    return out


def test_estimate_pitch_trim_recovers_true_angle():
    gm = GroundModel(calib_file=CALIB)
    for true in (-0.7, 0.0, 2.0, 2.5):
        trim, table = estimate_pitch_trim(_samples(true), gm)
        assert trim is not None and abs(trim - true) < 0.25, (true, trim, table)


def test_estimate_pitch_trim_needs_straight_lines():
    gm = GroundModel(calib_file=CALIB)
    trim, _ = estimate_pitch_trim([np.zeros((0, 2))] * 20, gm)
    assert trim is None
