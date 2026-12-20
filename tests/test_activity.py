from backend.models.activity_classifier import ActivityClassifier


def test_temporal_activity_and_fall_detection():
    clf = ActivityClassifier(window_frames=10, min_frames=6, conf_threshold=0.60)

    # Simulate walking across 6 frames
    for _ in range(6):
        act, conf, rev = clf.update(1, {"x1": 100, "y1": 100, "x2": 150, "y2": 260}, speed_px=7.0)
    assert act == "WALKING"
    assert conf >= 0.6

    # Simulate temporal fall (horizontal aspect + downward drop)
    clf_fall = ActivityClassifier(window_frames=10, min_frames=6, conf_threshold=0.60)
    for i in range(6):
        y = 100 + i * 10
        act, conf, rev = clf_fall.update(2, {"x1": 100, "y1": y, "x2": 280, "y2": y + 90}, speed_px=1.5)
    assert act == "FALLING"
    assert rev is True
