import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from coinvision import decode_image, detect_coins, draw_coin_overlay, load_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_images" / "coins"


def read_answers() -> list[dict[str, str]]:
    with (SAMPLE_DIR / "answers.csv").open(
        encoding="utf-8-sig",
        newline="",
    ) as source:
        return list(csv.DictReader(source))


@pytest.mark.parametrize("answer", read_answers(), ids=lambda answer: answer["file"])
def test_coin_samples_match_answer_csv(answer: dict[str, str]) -> None:
    image = load_image(SAMPLE_DIR / answer["file"])
    coins = detect_coins(image)
    actual_counts = Counter(coin.denomination for coin in coins)
    expected_counts = {
        10: int(answer["n_10"]),
        50: int(answer["n_50"]),
        100: int(answer["n_100"]),
        500: int(answer["n_500"]),
    }

    assert {value: actual_counts[value] for value in expected_counts} == expected_counts
    assert len(coins) == int(answer["count"])
    assert sum(coin.denomination for coin in coins) == int(answer["total_won"])


@pytest.mark.parametrize("image_bytes", [b"", b"not an image"])
def test_decode_image_rejects_empty_or_invalid_bytes(image_bytes: bytes) -> None:
    with pytest.raises(ValueError):
        decode_image(image_bytes)


def test_coin_overlay_does_not_mutate_source_image() -> None:
    image = load_image(SAMPLE_DIR / "coins_01_white.png")
    original = image.copy()

    draw_coin_overlay(image, detect_coins(image))

    assert np.array_equal(image, original)
