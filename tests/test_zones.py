from app.vision.detector import Detection
from app.vision.zones import detection_in_zone

BOTTOM_HALF = [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]


def test_feet_inside_zone():
    det = Detection(x1=100, y1=200, x2=150, y2=400, conf=0.9)  # feet at y=400 of 480
    assert detection_in_zone(det, BOTTOM_HALF, 640, 480)


def test_feet_outside_even_if_box_overlaps():
    # Box reaches into the zone, but feet (y=200) are above it -> not in zone
    det = Detection(x1=100, y1=50, x2=150, y2=200, conf=0.9)
    assert not detection_in_zone(det, BOTTOM_HALF, 640, 480)


def test_no_zone_means_whole_frame():
    det = Detection(0, 0, 10, 10, 0.5)
    assert detection_in_zone(det, None, 640, 480)
    assert detection_in_zone(det, [[0, 0], [1, 1]], 640, 480)  # < 3 points is ignored


def test_zone_is_resolution_independent():
    small = Detection(50, 100, 75, 200, 0.9)    # 320x240 frame
    big = Detection(200, 400, 300, 800, 0.9)    # same position in 1280x960
    assert detection_in_zone(small, BOTTOM_HALF, 320, 240) == detection_in_zone(big, BOTTOM_HALF, 1280, 960)
