"""Tests for splitting IMU propagation at camera frames."""

from __future__ import annotations

import numpy as np
import pytest

from trodestrack.models.filter_common import compute_imu_steps


def _steps_for_frame(steps, frame: int) -> list[tuple[int, float, bool]]:
    used = np.asarray(steps.sample_index[frame]) >= 0
    return list(
        zip(
            np.asarray(steps.sample_index[frame])[used].tolist(),
            np.asarray(steps.dt[frame])[used].tolist(),
            np.asarray(steps.is_measurement[frame])[used].tolist(),
            strict=True,
        )
    )


def test_steps_split_at_imu_samples_and_camera_frames():
    """Each step ends at a sample or a frame and uses the sample nearest its end."""

    steps = compute_imu_steps(
        t_imu=np.array([0.02, 0.05, 0.08, 0.14]), t_cam=np.array([0.0, 0.06, 0.12])
    )

    assert _steps_for_frame(steps, 0) == []
    # 0.00-0.02 (sample 0), 0.02-0.05 (sample 1), then held to the frame at 0.06.
    expected = {
        1: [(0, 0.02, True), (1, 0.03, True), (1, 0.01, False)],
        # 0.06-0.08 (sample 2), then to 0.12, which is nearest sample 3 at 0.14.
        2: [(2, 0.02, True), (3, 0.04, False)],
    }
    for frame, want in expected.items():
        got = _steps_for_frame(steps, frame)
        assert [(i, m) for i, _, m in got] == [(i, m) for i, _, m in want]
        np.testing.assert_allclose([d for _, d, _ in got], [d for _, d, _ in want])


def test_sample_on_a_camera_frame_adds_no_empty_step():
    steps = compute_imu_steps(
        t_imu=np.array([0.0, 0.5, 1.0]), t_cam=np.array([0.0, 1.0])
    )

    assert _steps_for_frame(steps, 1) == [(1, 0.5, True), (2, 0.5, True)]


@pytest.mark.parametrize("t_start", [0.0, 1_700_000_000.0])
def test_steps_sum_to_frame_intervals(t_start: float):
    """Holds through IMU gaps and for Unix times, which float32 cannot resolve."""

    t_cam = np.arange(0.0, 6.0, 1.0 / 30.0)
    t_imu = np.arange(0.5, 5.0, 0.01)
    t_imu = t_imu[(t_imu < 2.0) | (t_imu > 4.0)]

    steps = compute_imu_steps(t_imu + t_start, t_cam + t_start)

    np.testing.assert_allclose(
        np.asarray(steps.dt).sum(axis=1), np.r_[0.0, np.diff(t_cam)], atol=2e-6
    )
    measured = np.asarray(steps.sample_index)[np.asarray(steps.is_measurement)]
    np.testing.assert_array_equal(measured, np.arange(t_imu.size))


def test_long_silences_are_not_covered_by_a_held_sample():
    """Short gaps may hold a sample; long ones, and the ends, may not."""
    t_cam = np.arange(0.0, 3.0, 0.05)
    t_imu = np.arange(0.5, 2.5, 0.01)
    t_imu = t_imu[((t_imu < 1.0) | (t_imu > 1.05)) & ((t_imu < 1.5) | (t_imu > 2.0))]

    steps = compute_imu_steps(t_imu, t_cam)

    whole_frame = np.all(np.asarray(steps.has_imu) | (steps.sample_index < 0), axis=1)
    expected = ((t_cam > 0.52) & (t_cam < 1.49)) | ((t_cam > 2.06) & (t_cam < 2.49))
    np.testing.assert_array_equal(whole_frame[1:], expected[1:])
