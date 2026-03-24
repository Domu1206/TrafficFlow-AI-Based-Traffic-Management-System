from src.geometry import box_iou, point_in_expanded_box
from src.speed import SpeedEstimator


def test_iou_nonzero():
    score = box_iou((10, 10, 50, 50), (30, 30, 70, 70))
    assert score > 0


def test_point_in_expanded_box():
    assert point_in_expanded_box((110, 80), (100, 100, 140, 160), x_margin=0.4, y_margin=0.6)


def test_speed_estimator_returns_value():
    estimator = SpeedEstimator(
        pixel_to_meter=0.1,
        history_size=5,
        min_displacement_px=1.0,
        method="motion",
        min_track_age_frames=1,
    )
    assert estimator.update(1, (90, 90, 110, 120), 0.0, frame_height=240) is None
    speed = estimator.update(1, (110, 90, 130, 120), 1.0, frame_height=240)
    assert speed is not None
    assert speed > 0
