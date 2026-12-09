import csv
from pathlib import Path

import numpy as np
import pytest

from coinvision import load_image
from diffvision import detect_differences, draw_difference_overlay

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_images" / "diff"


def read_answers() -> list[dict[str, str]]:
    with (SAMPLE_DIR / "answers.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as source:
        return list(csv.DictReader(source))


def parse_boxes(value: str) -> list[tuple[int, int, int, int]]:
    return [
        tuple(int(coordinate) for coordinate in box.split(","))
        for box in value.split(";")
    ]


def box_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    first_x, first_y, first_width, first_height = first
    second_x, second_y, second_width, second_height = second
    intersection_width = max(
        0,
        min(first_x + first_width, second_x + second_width)
        - max(first_x, second_x),
    )
    intersection_height = max(
        0,
        min(first_y + first_height, second_y + second_height)
        - max(first_y, second_y),
    )
    intersection = intersection_width * intersection_height
    union = (
        first_width * first_height
        + second_width * second_height
        - intersection
    )
    return intersection / union


@pytest.mark.parametrize("answer", read_answers(), ids=lambda answer: answer["pair"])
def test_diff_samples_match_answer_csv(answer: dict[str, str]) -> None:
    image_a = load_image(SAMPLE_DIR / f"{answer['pair']}_a.png")
    image_b = load_image(SAMPLE_DIR / f"{answer['pair']}_b.png")
    regions = detect_differences(image_a, image_b)
    expected_boxes = parse_boxes(answer["boxes"])
    unmatched = set(range(len(regions)))

    assert len(regions) == int(answer["n_diff"])
    assert len(expected_boxes) == int(answer["n_diff"])
    for expected in expected_boxes:
        best_index = max(
            unmatched,
            key=lambda index: box_iou(
                expected,
                (
                    regions[index].x,
                    regions[index].y,
                    regions[index].width,
                    regions[index].height,
                ),
            ),
        )
        actual = regions[best_index]
        actual_box = (actual.x, actual.y, actual.width, actual.height)
        assert box_iou(expected, actual_box) >= 0.5
        unmatched.remove(best_index)

    assert not unmatched


def test_diff_detection_rejects_different_image_sizes() -> None:
    image_a = np.zeros((10, 10, 3), dtype=np.uint8)
    image_b = np.zeros((11, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="크기"):
        detect_differences(image_a, image_b)


def test_difference_overlay_does_not_mutate_source_image() -> None:
    image_a = load_image(SAMPLE_DIR / "diff_01_a.png")
    original = image_a.copy()

    draw_difference_overlay(image_a, detect_differences(
        image_a,
        load_image(SAMPLE_DIR / "diff_01_b.png"),
    ))

    assert np.array_equal(image_a, original)
