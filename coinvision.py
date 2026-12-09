import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

ImageArray = NDArray[np.uint8]
Denomination = Literal[10, 50, 100, 500]
_RADIAL_ANGLES = np.linspace(0, 2 * np.pi, 360, endpoint=False, dtype=np.float32)
_COIN_DIAMETERS_MM: dict[Denomination, tuple[float, ...]] = {
    10: (18.0, 22.86),
    50: (21.6,),
    100: (24.0,),
    500: (26.5,),
}


@dataclass(frozen=True, slots=True)
class PreprocessedImage:
    gray: ImageArray
    blurred: ImageArray
    edges: ImageArray


@dataclass(frozen=True, slots=True)
class CoinCandidate:
    x: int
    y: int
    radius: int


@dataclass(frozen=True, slots=True)
class DetectedCoin:
    x: int
    y: int
    radius: float
    denomination: Denomination


def decode_image(image_bytes: bytes) -> ImageArray:
    if not image_bytes:
        raise ValueError("이미지 데이터가 비어 있습니다.")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("지원하지 않거나 손상된 이미지입니다.")
    return image


def load_image(path: Path) -> ImageArray:
    return decode_image(path.read_bytes())


def preprocess_image(image: ImageArray) -> PreprocessedImage:
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("비어 있지 않은 uint8 이미지가 필요합니다.")

    source_gray = _to_grayscale(image)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(source_gray)
    blurred = cv2.GaussianBlur(gray, (9, 9), 1.8)
    edges = cv2.Canny(blurred, 80, 160)
    return PreprocessedImage(gray=gray, blurred=blurred, edges=edges)


def _to_grayscale(image: ImageArray) -> ImageArray:
    if image.ndim == 2:
        return image
    elif image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("이미지는 그레이스케일, BGR 또는 BGRA 형식이어야 합니다.")


def detect_coin_candidates(image: ImageArray) -> tuple[CoinCandidate, ...]:
    processed = preprocess_image(image)
    short_side = min(image.shape[:2])
    scale = short_side / 900

    circles = cv2.HoughCircles(
        processed.blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, round(130 * scale)),
        param1=100,
        param2=30,
        minRadius=max(10, round(65 * scale)),
        maxRadius=max(11, round(140 * scale)),
    )
    if circles is None:
        return ()

    candidates = (
        CoinCandidate(round(float(x)), round(float(y)), round(float(radius)))
        for x, y, radius in circles[0]
    )
    return tuple(sorted(candidates, key=lambda candidate: (candidate.y, candidate.x)))


def detect_coins(image: ImageArray) -> tuple[DetectedCoin, ...]:
    candidates = detect_coin_candidates(image)
    if not candidates:
        return ()

    source_gray = _to_grayscale(image)
    gradient_x = cv2.Sobel(source_gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(source_gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(gradient_x, gradient_y)
    hsv = _to_hsv(image)
    features: list[tuple[CoinCandidate, float, bool]] = []
    for candidate in candidates:
        radius = _estimate_outer_radius(gradient_magnitude, candidate)
        is_copper = _median_coin_saturation(hsv, candidate) > 50
        features.append((candidate, radius, is_copper))

    pixel_per_mm = _estimate_pixels_per_mm(features)
    denominations: list[DetectedCoin] = []
    for candidate, radius, is_copper in features:
        allowed_denominations: tuple[Denomination, ...] = (
            (10,) if is_copper else (50, 100, 500)
        )
        denomination = min(
            allowed_denominations,
            key=lambda value: min(
                abs(math.log(radius / (pixel_per_mm * diameter / 2)))
                for diameter in _COIN_DIAMETERS_MM[value]
            ),
        )
        denominations.append(
            DetectedCoin(
                x=candidate.x,
                y=candidate.y,
                radius=radius,
                denomination=denomination,
            )
        )
    return tuple(denominations)


def _estimate_pixels_per_mm(
    features: list[tuple[CoinCandidate, float, bool]],
) -> float:
    scale_hypotheses = [
        radius / (diameter / 2)
        for _, radius, is_copper in features
        for denomination in ((10,) if is_copper else (50, 100, 500))
        for diameter in _COIN_DIAMETERS_MM[denomination]
    ]

    best_scale = scale_hypotheses[0]
    best_error = float("inf")
    for scale in scale_hypotheses:
        total_error = 0.0
        for _, radius, is_copper in features:
            allowed_denominations: tuple[Denomination, ...] = (
                (10,) if is_copper else (50, 100, 500)
            )
            residual = min(
                abs(math.log(radius / (scale * diameter / 2)))
                for denomination in allowed_denominations
                for diameter in _COIN_DIAMETERS_MM[denomination]
            )
            total_error += residual**2
        if total_error < best_error:
            best_scale = scale
            best_error = total_error
    return best_scale


def _to_hsv(image: ImageArray) -> ImageArray | None:
    if image.ndim == 2:
        return None
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


def _median_coin_saturation(
    hsv: ImageArray | None,
    candidate: CoinCandidate,
) -> float:
    if hsv is None:
        return 0

    height, width = hsv.shape[:2]
    left = max(0, candidate.x - candidate.radius)
    right = min(width, candidate.x + candidate.radius + 1)
    top = max(0, candidate.y - candidate.radius)
    bottom = min(height, candidate.y + candidate.radius + 1)
    saturation = hsv[top:bottom, left:right, 1]
    y_coordinates, x_coordinates = np.ogrid[top:bottom, left:right]
    distance_squared = (x_coordinates - candidate.x) ** 2 + (
        y_coordinates - candidate.y
    ) ** 2
    inner_radius = candidate.radius * 0.28
    outer_radius = candidate.radius * 0.68
    coin_area = (distance_squared >= inner_radius**2) & (
        distance_squared <= outer_radius**2
    )
    return float(np.median(saturation[coin_area]))


def _estimate_outer_radius(
    gradient_magnitude: NDArray[np.float32],
    candidate: CoinCandidate,
) -> float:
    radii = range(max(20, candidate.radius - 6), candidate.radius + 22)
    scores: list[tuple[int, float]] = []
    for radius in radii:
        map_x = (
            candidate.x + radius * np.cos(_RADIAL_ANGLES)
        ).astype(np.float32).reshape(1, -1)
        map_y = (
            candidate.y + radius * np.sin(_RADIAL_ANGLES)
        ).astype(np.float32).reshape(1, -1)
        circumference = cv2.remap(
            gradient_magnitude,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        scores.append((radius, float(circumference.mean())))

    strongest_score = max(score for _, score in scores)
    outer_edge_threshold = strongest_score * 0.5
    return float(
        max(radius for radius, score in scores if score >= outer_edge_threshold)
    )


def draw_coin_overlay(
    image: ImageArray,
    coins: tuple[DetectedCoin, ...],
) -> ImageArray:
    overlay = _to_bgr(image)
    for coin in coins:
        radius = round(coin.radius)
        center = (coin.x, coin.y)
        cv2.circle(overlay, center, radius, (40, 220, 40), 3)
        cv2.circle(overlay, center, 4, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            str(coin.denomination),
            (max(0, coin.x - radius), max(20, coin.y - radius - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return overlay


def draw_candidate_overlay(
    image: ImageArray,
    candidates: tuple[CoinCandidate, ...],
) -> ImageArray:
    overlay = _to_bgr(image)

    for candidate in candidates:
        center = (candidate.x, candidate.y)
        cv2.circle(overlay, center, candidate.radius, (40, 220, 40), 3)
        cv2.circle(overlay, center, 4, (0, 0, 255), -1)
    return overlay


def _to_bgr(image: ImageArray) -> ImageArray:
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("비어 있지 않은 uint8 이미지가 필요합니다.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("이미지는 그레이스케일, BGR 또는 BGRA 형식이어야 합니다.")
