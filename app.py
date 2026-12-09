import csv
from collections import Counter
import math
import os
from pathlib import Path
import time

import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from coinvision import (
    DetectedCoin,
    ImageArray,
    decode_image,
    detect_coins,
    draw_coin_overlay,
    load_image,
)
from diffvision import (
    DifferenceRegion,
    detect_differences,
    draw_difference_overlay,
)

PROJECT_ROOT = Path(__file__).resolve().parent
COIN_SAMPLE_DIR = PROJECT_ROOT / "sample_images" / "coins"
DIFF_SAMPLE_DIR = PROJECT_ROOT / "sample_images" / "diff"
DENOMINATIONS = (10, 50, 100, 500)
GAME_DURATION_SECONDS = 60


def is_community_cloud() -> bool:
    return os.environ.get("IS_STREAMLIT_CLOUD", "").strip().lower() in {
        "1",
        "true",
    }


def read_coin_answers() -> dict[str, dict[str, int]]:
    answer_path = COIN_SAMPLE_DIR / "answers.csv"
    with answer_path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        return {
            row["file"]: {
                "10원": int(row["n_10"]),
                "50원": int(row["n_50"]),
                "100원": int(row["n_100"]),
                "500원": int(row["n_500"]),
                "합계": int(row["total_won"]),
            }
            for row in rows
        }


def show_results(
    image: ImageArray,
    coins: tuple[DetectedCoin, ...],
    sample_name: str | None,
    answers: dict[str, dict[str, int]],
) -> None:
    if not coins:
        st.image(image, channels="BGR", caption="입력한 사진")
        st.warning("동전을 찾지 못했습니다. 동전이 잘 보이도록 사진을 다시 선택해 주세요.")
        return

    counts = Counter(coin.denomination for coin in coins)
    total = sum(coin.denomination for coin in coins)
    overlay = draw_coin_overlay(image, coins)

    image_column, results_column = st.columns((3, 2))
    with image_column:
        st.image(
            overlay,
            channels="BGR",
            width="stretch",
            caption="초록색 원은 검출 위치, 빨간 숫자는 분류 결과입니다.",
        )
    with results_column:
        st.subheader("인식 결과")
        for start in (0, 2):
            metric_columns = st.columns(2)
            for column, denomination in zip(
                metric_columns,
                DENOMINATIONS[start : start + 2],
            ):
                with column:
                    st.metric(f"{denomination}원", counts[denomination])
        st.metric("합계", f"{total:,}원")

        if sample_name is not None:
            with st.expander("예제 정답 보기"):
                st.write(answers[sample_name])


def read_diff_pairs() -> tuple[str, ...]:
    return tuple(
        sorted(path.stem.removesuffix("_a") for path in DIFF_SAMPLE_DIR.glob("*_a.png"))
    )


def map_component_click(
    click_data: object,
    image: ImageArray,
) -> tuple[int, int, int] | None:
    if click_data is None:
        return None
    if not isinstance(click_data, dict):
        raise ValueError("클릭 좌표를 읽지 못했습니다. 다시 클릭해 주세요.")

    coordinates = {}
    for name in ("x", "y", "width", "height", "unix_time"):
        value = click_data.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("클릭 좌표 형식이 올바르지 않습니다. 다시 클릭해 주세요.")
        coordinates[name] = float(value)

    display_width = coordinates["width"]
    display_height = coordinates["height"]
    if display_width <= 0 or display_height <= 0:
        raise ValueError("이미지 표시 크기를 읽지 못했습니다. 다시 클릭해 주세요.")

    displayed_x = coordinates["x"]
    displayed_y = coordinates["y"]
    if not (
        0 <= displayed_x <= display_width
        and 0 <= displayed_y <= display_height
    ):
        raise ValueError("이미지 바깥의 클릭은 처리할 수 없습니다.")

    image_height, image_width = image.shape[:2]
    x = min(image_width - 1, int(displayed_x * image_width / display_width))
    y = min(image_height - 1, int(displayed_y * image_height / display_height))
    return x, y, int(coordinates["unix_time"])


def find_clicked_region(
    x: int,
    y: int,
    regions: tuple[DifferenceRegion, ...],
) -> int | None:
    for index, region in enumerate(regions):
        if (
            region.x <= x < region.x + region.width
            and region.y <= y < region.y + region.height
        ):
            return index
    return None


@st.fragment(run_every=1)
def render_active_game(
    pair_name: str,
    image_a: ImageArray,
    image_b: ImageArray,
    regions: tuple[DifferenceRegion, ...],
) -> None:
    remaining = max(
        0,
        math.ceil(st.session_state["diff_game_deadline"] - time.monotonic()),
    )
    if remaining == 0:
        st.session_state["diff_game_active"] = False
        st.session_state["diff_game_result"] = "timeout"
        st.session_state["diff_game_result_pair"] = pair_name
        st.rerun()

    found = st.session_state["diff_game_found"]
    st.metric("남은 시간", f"{remaining}초")
    st.write(f"찾은 차이: {len(found)} / {len(regions)}")

    image_a_column, image_b_column = st.columns(2)
    with image_a_column:
        st.caption("A 사진 — 다른 곳을 클릭하세요")
        click_data = streamlit_image_coordinates(
            cv2.cvtColor(image_a, cv2.COLOR_BGR2RGB),
            width="stretch",
            key=f"diff-click-{st.session_state['diff_game_round']}",
            cursor="crosshair",
        )
    with image_b_column:
        st.caption("B 사진 — A 사진과 비교하세요")
        st.image(image_b, channels="BGR", width="stretch")

    try:
        click = map_component_click(click_data, image_a)
    except ValueError as error:
        st.error(str(error))
        return

    if click is not None:
        x, y, event_time = click
        if event_time > st.session_state["diff_game_last_click"]:
            st.session_state["diff_game_last_click"] = event_time
            region_index = find_clicked_region(x, y, regions)
            if region_index is None:
                st.session_state["diff_game_feedback"] = (
                    "error",
                    "다른 곳이 아닙니다. 두 사진을 다시 비교해 보세요.",
                )
            elif region_index in found:
                st.session_state["diff_game_feedback"] = (
                    "info",
                    "이미 찾은 곳입니다. 다른 곳을 찾아보세요.",
                )
            else:
                found.add(region_index)
                st.session_state["diff_game_feedback"] = (
                    "success",
                    f"맞았습니다! {len(found)} / {len(regions)}곳을 찾았습니다.",
                )
                if len(found) == len(regions):
                    st.session_state["diff_game_active"] = False
                    st.session_state["diff_game_result"] = "won"
                    st.session_state["diff_game_result_pair"] = pair_name
                    st.rerun()

    feedback = st.session_state["diff_game_feedback"]
    if feedback is not None:
        message_type, message = feedback
        getattr(st, message_type)(message)


def show_difference_game() -> None:
    st.subheader("틀린 그림 찾기")
    st.write("60초 안에 두 사진의 다른 곳을 찾아 A 사진에서 클릭하세요.")

    pairs = read_diff_pairs()
    if not pairs:
        st.error("차이 찾기 예제 사진을 찾을 수 없습니다.")
        return

    active = st.session_state.get("diff_game_active", False)
    selected_pair = st.selectbox(
        "예제 쌍",
        pairs,
        disabled=active,
        key="diff_pair_select",
    )
    image_a = load_image(DIFF_SAMPLE_DIR / f"{selected_pair}_a.png")
    image_b = load_image(DIFF_SAMPLE_DIR / f"{selected_pair}_b.png")
    regions = detect_differences(image_a, image_b)
    if not regions:
        st.warning("다른 곳을 찾지 못했습니다. 예제 쌍을 바꿔 주세요.")
        return

    if not active:
        image_a_column, image_b_column = st.columns(2)
        with image_a_column:
            st.caption("A 사진")
            st.image(image_a, channels="BGR", width="stretch")
        with image_b_column:
            st.caption("B 사진")
            st.image(image_b, channels="BGR", width="stretch")

        result = st.session_state.get("diff_game_result")
        result_pair = st.session_state.get("diff_game_result_pair")
        if result_pair == selected_pair:
            if result == "won":
                st.success("성공! 제한 시간 안에 모든 다른 곳을 찾았습니다.")
            elif result == "timeout":
                st.warning("시간이 끝났습니다. 표시된 상자로 다른 곳을 확인해 보세요.")
            st.image(
                draw_difference_overlay(image_a, regions),
                channels="BGR",
                width="stretch",
                caption="영상 처리로 찾은 다른 곳",
            )

        if st.button("60초 게임 시작", disabled=not regions):
            st.session_state["diff_game_active"] = True
            st.session_state["diff_game_pair"] = selected_pair
            st.session_state["diff_game_deadline"] = (
                time.monotonic() + GAME_DURATION_SECONDS
            )
            st.session_state["diff_game_found"] = set()
            st.session_state["diff_game_round"] = (
                st.session_state.get("diff_game_round", 0) + 1
            )
            st.session_state["diff_game_last_click"] = 0
            st.session_state["diff_game_feedback"] = None
            st.session_state["diff_game_result"] = None
            st.session_state["diff_game_result_pair"] = None
            st.rerun()
        return

    if st.session_state["diff_game_pair"] != selected_pair:
        st.session_state["diff_game_active"] = False
        st.rerun()

    render_active_game(selected_pair, image_a, image_b, regions)


def main() -> None:
    st.set_page_config(page_title="한국 동전 인식", page_icon="🪙", layout="wide")
    st.title("한국 동전 인식")
    st.caption("사진 속 10원·50원·100원·500원을 영상 처리로 찾아 합계를 계산합니다.")

    answers = read_coin_answers()
    coin_tab, game_tab = st.tabs(("동전 인식", "틀린 그림 찾기"))
    with coin_tab:
        if is_community_cloud():
            st.info(
                "Community Cloud에서는 개인정보 보호를 위해 파일 업로드와 "
                "카메라 입력을 사용할 수 없습니다. 예제 사진만 이용해 주세요."
            )
            input_mode = "예제 사진"
        else:
            input_mode = st.radio(
                "사진 가져오기",
                ("예제 사진", "파일 업로드", "카메라"),
                horizontal=True,
            )

        image = None
        sample_name = None
        if input_mode == "예제 사진":
            sample_name = st.selectbox("예제 선택", tuple(answers))
            image = load_image(COIN_SAMPLE_DIR / sample_name)
        elif input_mode == "파일 업로드":
            uploaded_file = st.file_uploader(
                "사진 파일 선택",
                type=("png", "jpg", "jpeg"),
            )
            if uploaded_file is None:
                st.info("분석할 사진을 업로드해 주세요.")
            else:
                try:
                    image = decode_image(uploaded_file.getvalue())
                except ValueError as error:
                    st.error(str(error))
        else:
            camera_image = st.camera_input("동전 사진 촬영")
            if camera_image is None:
                st.info("카메라로 동전 사진을 촬영해 주세요.")
            else:
                try:
                    image = decode_image(camera_image.getvalue())
                except ValueError as error:
                    st.error(str(error))

        if image is not None:
            show_results(image, detect_coins(image), sample_name, answers)

    with game_tab:
        show_difference_game()


if __name__ == "__main__":
    main()
