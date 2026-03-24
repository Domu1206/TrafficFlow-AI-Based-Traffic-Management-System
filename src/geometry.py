from __future__ import annotations

from typing import Iterable, Tuple

BBox = Tuple[int, int, int, int]


def clip_bbox(box: BBox, width: int, height: int) -> BBox:
    x1, y1, x2, y2 = box
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def box_center(box: BBox) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def box_area(box: BBox) -> int:
    x1, y1, x2, y2 = box
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    return width * height


def box_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = box_area(box_a) + box_area(box_b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def point_in_expanded_box(point: tuple[int, int], box: BBox, x_margin: float = 0.2, y_margin: float = 0.35) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    ex1 = int(x1 - w * x_margin)
    ex2 = int(x2 + w * x_margin)
    ey1 = int(y1 - h * y_margin)
    ey2 = int(y2 + h * y_margin)
    return ex1 <= x <= ex2 and ey1 <= y <= ey2


def best_iou_match(candidate: BBox, others: Iterable[BBox]) -> tuple[float, int]:
    best = 0.0
    best_idx = -1
    for idx, box in enumerate(others):
        score = box_iou(candidate, box)
        if score > best:
            best = score
            best_idx = idx
    return best, best_idx
