from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from app import find_clicked_region, map_component_click
from diffvision import DifferenceRegion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"


def test_local_input_modes_are_available(monkeypatch) -> None:
    monkeypatch.delenv("IS_STREAMLIT_CLOUD", raising=False)
    app_test = AppTest.from_file(str(APP_PATH)).run()

    assert not app_test.exception
    assert app_test.radio[0].value == "예제 사진"
    assert len(app_test.file_uploader) == 0
    assert len(app_test.camera_input) == 0

    app_test.radio[0].set_value("파일 업로드").run()
    assert not app_test.exception
    assert len(app_test.file_uploader) == 1

    app_test.radio[0].set_value("카메라").run()
    assert not app_test.exception
    assert len(app_test.camera_input) == 1


def test_community_cloud_hides_user_photo_inputs(monkeypatch) -> None:
    monkeypatch.setenv("IS_STREAMLIT_CLOUD", "true")
    app_test = AppTest.from_file(str(APP_PATH)).run()

    assert not app_test.exception
    assert len(app_test.radio) == 0
    assert len(app_test.file_uploader) == 0
    assert len(app_test.camera_input) == 0
    assert {metric.label: metric.value for metric in app_test.metric}["합계"] == "760원"


def test_game_can_start_with_selected_sample_pair(monkeypatch) -> None:
    monkeypatch.delenv("IS_STREAMLIT_CLOUD", raising=False)
    app_test = AppTest.from_file(str(APP_PATH)).run()
    app_test.selectbox[1].set_value("diff_02").run()
    app_test.button[0].click().run()

    assert not app_test.exception
    assert {metric.label: metric.value for metric in app_test.metric}["남은 시간"] == "60초"


def test_component_click_maps_to_original_image_coordinates() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    click_data = {
        "x": 100,
        "y": 50,
        "width": 400,
        "height": 300,
        "unix_time": 123,
    }

    assert map_component_click(click_data, image) == (200, 100, 123)


def test_component_click_rejects_zero_display_size() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    click_data = {"x": 1, "y": 1, "width": 0, "height": 10, "unix_time": 123}

    try:
        map_component_click(click_data, image)
    except ValueError as error:
        assert "표시 크기" in str(error)
    else:
        raise AssertionError("크기가 0인 좌표를 거부해야 합니다.")


def test_click_region_uses_half_open_rectangle_bounds() -> None:
    regions = (DifferenceRegion(x=10, y=20, width=5, height=6),)

    assert find_clicked_region(10, 20, regions) == 0
    assert find_clicked_region(14, 25, regions) == 0
    assert find_clicked_region(15, 25, regions) is None
