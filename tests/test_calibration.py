import numpy as np
import pytest
from vision.geometry.calibration import CalibrationError, CalibrationStore, GroundCalibration

IMG = [[100, 500], [500, 500], [400, 100], [200, 100], [300, 300]]


def _world(H, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return (p[:, :2] / p[:, 2:]).tolist()


def test_exact_homography_and_projection():
    H = np.array([[0.05, 0.01, -3], [0.0, -0.12, 60], [0.0, 0.0004, 1]])
    world = _world(H, IMG)
    cal = GroundCalibration.compute(IMG, world)
    assert cal.mean_error_m < 1e-6
    assert np.allclose(cal.to_ground(IMG), world, atol=1e-6)
    assert np.allclose(cal.to_image(world), IMG, atol=1e-4)


def test_aligned_points_refused():
    with pytest.raises(CalibrationError):
        GroundCalibration.compute([[0, 0], [10, 10], [20, 20], [30, 30]], [[0, 0], [1, 1], [2, 2], [3, 3]])


def test_large_error_warning():
    world = [[0, 0], [4, 0], [4, 20], [0, 20], [2, 15]]     # dernier point incohérent
    cal = GroundCalibration.compute(IMG, world)
    assert cal.mean_error_m > 0.5 and any("erreur" in w for w in cal.warnings)


def test_store_versions_and_rollback(tmp_path):
    st = CalibrationStore(tmp_path / "cam")
    H = np.array([[0.05, 0, 0], [0, -0.1, 50], [0, 0, 1]])
    v1 = st.save(GroundCalibration.compute(IMG, _world(H, IMG)))
    sig1 = st.signature()
    v2 = st.save(GroundCalibration.compute(IMG, _world(H * 1.0001, IMG)))
    assert (v1, v2) == (1, 2) and st.active_version() == 2 and st.signature() != sig1
    assert st.rollback() == 1 and st.load().version == 1
