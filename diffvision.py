from dataclasses import dataclass

import cv2
import numpy as np

from coinvision import ImageArray

_DIFFERENCE_THRESHOLD = 20
_MIN_CONTOUR_AREA = 20
_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)
_CLOSE_KERNEL = np.ones((5, 5), dtype=np.uint8)
_ALIGNMENT_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    200,
    1e-7,
)


@dataclass(frozen=True, slots=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int


def detect_differences(
    image_a: ImageArray,
    image_b: ImageArray,
) -> tuple[DifferenceRegion, ...]:
    _validate_image_pair(image_a, image_b)

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(
            gray_a,
            gray_b,
            warp_matrix,
            cv2.MOTION_EUCLIDEAN,
            _ALIGNMENT_CRITERIA,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError("두 사진을 정렬하지 못했습니다.") from error

    height, width = image_a.shape[:2]
    aligned_b = cv2.warpAffine(
        image_b,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    color_difference = cv2.absdiff(image_a, aligned_b)
    gray_difference = cv2.cvtColor(color_difference, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(
        gray_difference,
        _DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    regions = (
        DifferenceRegion(*cv2.boundingRect(contour))
        for contour in contours
        if cv2.contourArea(contour) >= _MIN_CONTOUR_AREA
    )
    return tuple(sorted(regions, key=lambda region: (region.y, region.x)))


def draw_difference_overlay(
    image: ImageArray,
    regions: tuple[DifferenceRegion, ...],
) -> ImageArray:
    _validate_image(image)
    overlay = image.copy()
    for region in regions:
        cv2.rectangle(
            overlay,
            (region.x, region.y),
            (region.x + region.width, region.y + region.height),
            (0, 0, 255),
            2,
        )
    return overlay


def _validate_image_pair(image_a: ImageArray, image_b: ImageArray) -> None:
    _validate_image(image_a)
    _validate_image(image_b)
    if image_a.shape != image_b.shape:
        raise ValueError("두 사진의 크기가 같아야 합니다.")


def _validate_image(image: ImageArray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("BGR 형식의 비어 있지 않은 uint8 이미지가 필요합니다.")
    if image.size == 0:
        raise ValueError("BGR 형식의 비어 있지 않은 uint8 이미지가 필요합니다.")
